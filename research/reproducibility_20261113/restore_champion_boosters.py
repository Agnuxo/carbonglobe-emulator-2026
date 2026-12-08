"""Restore and export the historical CarbonGlobe LightGBM models.

The original H2/H3/H4 scripts retained predictions but not their fitted boosters.
This utility repeats their frozen recipes with an explicit CPU thread policy,
exports all eight boosters and preprocessing parameters, and compares archived arrays.
It never submits predictions, changes a GPU job, or writes into the input data.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
import mmap
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

AGES = [1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500]
SCENARIOS = ["ssp126", "ssp585"]
BAD = list(range(8, 32)) + [135]
OFF_VALUES = [-0.900947, -0.401412, -0.532395, 0.117938, 0.259026, 0.127815, 0.084656]
FACTOR_VALUES = [0.876341, 0.876, 0.8413, 0.9540, 0.8440, 0.8438, 0.8588]
HISTORICAL_THREADS = False
MODEL_RECIPES = {}

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)

def release_mapped_pages(*arrays):
    """Discard resident pages of read-only mappings after extracting small values."""
    for array in arrays:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None and hasattr(mapping, "madvise"):
            mapping.madvise(mmap.MADV_DONTNEED)
    gc.collect()

def anchor(y):
    log_ages = np.log(np.array(AGES, float))
    positions = np.log(np.array(AGES, float) + 40)
    upper = np.searchsorted(log_ages, positions).clip(1, 14)
    lower = upper - 1
    weight = ((positions - log_ages[lower]) / (log_ages[upper] - log_ages[lower])).clip(0, 1)
    return y[:, lower, :] * (1 - weight)[None, :, None] + y[:, upper, :] * weight[None, :, None]

def features(y, climate=None, family="h2"):
    """Match the historical concatenate-and-cast exactly, using bounded memory."""
    n = y.shape[0]
    age = np.broadcast_to(np.array(AGES, np.float32)[None, :, None], (n, 15, 1))
    blocks = [age, np.log(age), y]
    if family == "h2":
        blocks.extend([anchor(y), np.broadcast_to(y.reshape(n, 1, -1), (n, 15, 105))])
    elif family == "h4":
        blocks.extend([anchor(y)[:, :, :2],
                       np.broadcast_to(y[:, :, :2].reshape(n, 1, -1), (n, 15, 30)),
                       y[:, :, 0].max(1, keepdims=True)[:, :, None] - y[:, :, :1]])
    else:
        raise ValueError(f"Unknown feature family: {family}")
    if climate is not None:
        blocks.append(np.broadcast_to(climate[:, None, :], (n, 15, climate.shape[1])))
    width = sum(block.shape[2] for block in blocks)
    output = np.empty((n, 15, width), np.float32)
    column = 0
    for block in blocks:
        output[:, :, column:column + block.shape[2]] = block
        column += block.shape[2]
    return output.reshape(n * 15, width)

def climate_features(x):
    good = np.array([i for i in range(136) if i not in BAD])
    value = x[:, :, good]
    return np.concatenate([value.mean(1), value[:, 30:].mean(1) - value[:, :10].mean(1)], 1).astype(np.float32)

def map_initial(y, quantile_test, quantile_train):
    result = np.empty_like(y)
    for age in range(15):
        for variable in range(7):
            result[:, age, variable] = np.interp(
                y[:, age, variable], quantile_test[age, variable], quantile_train[age, variable])
    return result

def affine_initial(y):
    result = (y - np.array(OFF_VALUES, np.float32)) / np.array(FACTOR_VALUES, np.float32)
    for variable in (0, 1, 2, 3, 6):
        result[..., variable] = np.maximum(result[..., variable], 0)
    result[..., 0] = np.minimum(result[..., 0], 35)
    return result.astype(np.float32)

def model_parameters(family):
    shared = dict(num_leaves=63, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, n_jobs=({"h2": 6, "h3": 3, "h4": 3}[family] if HISTORICAL_THREADS else 2),
                  verbose=-1, random_state=0)
    if family == "h2":
        return dict(shared, n_estimators=600, learning_rate=0.05, colsample_bytree=0.5)
    if family == "h3":
        return dict(shared, n_estimators=400, learning_rate=0.06, colsample_bytree=0.3)
    return dict(shared, n_estimators=500, learning_rate=0.05, colsample_bytree=0.4)

def compare(array, reference, tolerance):
    expected = np.load(reference, mmap_mode="r")
    if expected.shape != array.shape:
        raise ValueError(f"Historical shape mismatch at {reference}: {expected.shape} != {array.shape}")
    difference = array.astype(np.float64) - expected.astype(np.float64)
    maximum = float(np.abs(difference).max())
    return {"reference": str(reference), "reference_sha256": digest(reference),
            "shape": list(array.shape), "maximum_absolute_difference": maximum,
            "mean_squared_difference": float(np.mean(difference * difference)),
            "tolerance": tolerance, "matches_tolerance": maximum <= tolerance,
            "exact_array_match": bool(np.array_equal(array, expected))}

def prepare(data, output):
    y0 = np.load(data / "train_y0.npy")
    yd = np.load(data / "train_ydec.npy", mmap_mode="r")
    xa = np.load(data / "train_xann.npy", mmap_mode="r")
    if y0.shape != (54152, 15, 7) or yd.shape != (54152, 15, 41, 7) or xa.shape != (54152, 40, 136):
        raise ValueError("The historical data contract does not match.")
    test = {scenario: np.load(data / f"{scenario}_test_y0.npy") for scenario in SCENARIOS}
    probability = np.linspace(0, 100, 2001)
    quantile_test = np.zeros((15, 7, probability.size))
    quantile_train = np.zeros_like(quantile_test)
    pooled = np.concatenate([test[s] for s in SCENARIOS], 0)
    for age in range(15):
        for variable in range(7):
            values = np.percentile(pooled[:, age, variable], probability)
            quantile_test[age, variable] = np.maximum.accumulate(values + np.arange(probability.size) * 1e-9)
            quantile_train[age, variable] = np.percentile(y0[:, age, variable], probability)
    np.savez(output / "quantile_map.npz", probability=probability,
             quantile_test=quantile_test, quantile_train=quantile_train)
    mapped = {s: map_initial(test[s], quantile_test, quantile_train) for s in SCENARIOS}
    stats = np.load(data / "data_stats.npz")
    xm = stats["x_mean"].astype(np.float32)
    xs = (stats["x_std"] + 1e-10).astype(np.float32)
    ym = stats["y_mean"].astype(np.float32)
    ys = (stats["y_std"] + 1e-10).astype(np.float32)
    sample = np.asarray(xa[::97], np.float32)
    anomaly_sd = (sample - sample.mean(1, keepdims=True)).std((0, 1)) + 1e-6
    z = (np.asarray(yd[::211], np.float32).reshape(-1, 7) - ym) / ys
    low, high = z.min(0), z.max(0)
    span = high - low
    np.savez(output / "dynamics_preprocessing.npz", xm=xm, xs=xs, ym=ym, ys=ys,
             anomaly_sd=anomaly_sd, lower=low - .25 * span, upper=high + .25 * span,
             bad=np.array(BAD, np.int64), ages=np.array(AGES), scale=np.array([10.90645, 3.39567]))
    scale = np.array([10.90645, 3.39567], np.float64)
    fitted_anchor = anchor(y0.astype(np.float64))[:, :, :2] / scale
    target = np.asarray(yd[:, :, 40, :2], np.float64) / scale
    coefficients = np.zeros((15, 2, 2))
    for age in range(15):
        for variable in range(2):
            matrix = np.stack([fitted_anchor[:, age, variable], np.ones(y0.shape[0])], 1)
            coefficients[age, variable], *_ = np.linalg.lstsq(matrix, target[:, age, variable], rcond=None)
    np.save(output / "C01_affine_coefficients.npy", coefficients)
    del target, fitted_anchor, sample, pooled
    release_mapped_pages(yd, xa)
    return y0, yd, xa, test, mapped

def fit_pair(family, name, x, target, holdout, test_features, baseline, output, records, resume=False):
    n_test = test_features[SCENARIOS[0]].shape[0] // 15
    result = np.zeros((2, n_test, 15, 2), np.float64 if family == "h2" else np.float32)
    default_parameters = model_parameters(family)
    for variable, label in enumerate(("height", "agb")):
        parameters = dict(MODEL_RECIPES.get(name + "_" + label, default_parameters))
        started = time.monotonic()
        path = output / f"{name}_{label}.txt"
        existing = next((item for item in records if item["name"] == name and item["target"] == label), None)
        if path.exists():
            if not resume or existing is None or existing["sha256"] != digest(path):
                raise RuntimeError(f"Existing model requires --resume and a verified progress record: {path}")
            restored = lgb.Booster(model_file=str(path))
            model = None
            mismatch = existing["save_reload_maximum_difference"]
            prediction = restored.predict(x[holdout], num_threads=parameters["n_jobs"])
            validation_mse = float(np.mean((prediction - target[holdout, variable]) ** 2))
            existing["validation_mse"] = validation_mse
            del prediction
        else:
            model = lgb.LGBMRegressor(**parameters)
            model.fit(x[~holdout], target[~holdout, variable])
            prediction = model.predict(x[holdout])
            validation_mse = float(np.mean((prediction - target[holdout, variable]) ** 2))
            temporary = path.with_suffix(".txt.tmp")
            model.booster_.save_model(str(temporary))
            temporary.replace(path)
            restored = lgb.Booster(model_file=str(path))
            mismatch = 0.0
            del prediction
        for scenario_index, scenario in enumerate(SCENARIOS):
            reread = restored.predict(test_features[scenario], num_threads=2)
            if model is not None:
                expected = model.predict(test_features[scenario])
                mismatch = max(mismatch, float(np.max(np.abs(expected - reread))))
            else:
                expected = reread
            if baseline is not None:
                expected = baseline[scenario][:, :, variable].ravel() + expected
            result[scenario_index, :, :, variable] = expected.reshape(n_test, 15)
        if existing is None:
            item = {"family": family, "name": name, "target": label, "parameters": parameters,
                    "model_path": str(path), "sha256": digest(path), "validation_mse": validation_mse,
                    "save_reload_maximum_difference": mismatch,
                    "seconds": time.monotonic() - started}
            records.append(item)
        else:
            item = existing
            item["resumed_from_verified_model"] = True
            item["resume_inference_seconds"] = time.monotonic() - started
        write_json(output / "booster_training_progress.json", records)
        print(json.dumps(item), flush=True)
        if mismatch != 0.0:
            raise RuntimeError(f"Booster save/load roundtrip mismatch for {path}.")
        del model, restored
        gc.collect()
    return result

def recover(args):
    if lgb.__version__ != "4.6.0":
        raise RuntimeError(f"Historical LightGBM 4.6.0 required; got {lgb.__version__}.")
    output = args.output.resolve()
    data = args.data.resolve()
    if output == data or data in output.parents:
        raise ValueError("Choose a new output directory outside the data directory.")
    output.mkdir(parents=True, exist_ok=True)
    memory = Path("/proc/meminfo")
    if memory.exists():
        available = int(next(line.split()[1] for line in memory.read_text().splitlines() if line.startswith("MemAvailable:"))) * 1024
        if available < 6 * 1024 ** 3:
            raise RuntimeError("At least 6 GiB of available host memory is required before recovery.")
    started = time.monotonic()
    progress = output / "booster_training_progress.json"
    records = json.loads(progress.read_text()) if args.resume and progress.exists() else []
    comparisons = {}
    y0, yd, xa, test, mapped = prepare(data, output)
    scale = np.array([10.90645, 3.39567], np.float64)
    target = (np.asarray(yd[:, :, 40, :2]) / scale).reshape(-1, 2).astype(np.float32)
    release_mapped_pages(yd, xa)

    # H2: identical deterministic site holdout and feature casting, with explicit thread policy.
    rng = np.random.default_rng(0)
    hold_sites = rng.random(y0.shape[0]) < 0.1
    np.save(output / "h2_holdout_sites.npy", hold_sites)
    x = features(y0)
    xt = {s: features(mapped[s]) for s in SCENARIOS}
    predictions = fit_pair("h2", "H2", x, target, np.repeat(hold_sites, 15), xt, None, output, records, args.resume) * scale
    np.save(output / "L_map.npy", predictions)
    comparisons["L_map"] = (compare(predictions, args.references / "L_map.npy", args.tolerance)
                           if args.references else {"status": "not_run_no_historical_reference", "matches_tolerance": None})
    del x, xt, predictions
    gc.collect()

    # H3: 35% deterministic site subset, then a 10% holdout from the same RNG stream.
    rng = np.random.default_rng(0)
    index = np.sort(rng.choice(y0.shape[0], size=int(0.35 * y0.shape[0]), replace=False))
    hold_sites = rng.random(index.size) < .1
    np.savez(output / "h3_split.npz", sites=index, holdout=hold_sites)
    x = features(y0[index], climate_features(np.asarray(xa[index], np.float32)))
    h3_target = (np.asarray(yd[index, :, 40, :2]) / scale).reshape(-1, 2).astype(np.float32)
    xt = {s: features(mapped[s], climate_features(np.asarray(np.load(data / f"test_xann_{s}.npy", mmap_mode="r"), np.float32))) for s in SCENARIOS}
    release_mapped_pages(yd, xa)
    predictions = fit_pair("h3", "H3", x, h3_target, np.repeat(hold_sites, 15), xt, None, output, records, args.resume)
    np.save(output / "L2_map.npy", predictions)
    comparisons["L2_map"] = (compare(predictions, args.references / "L2_map.npy", args.tolerance)
                           if args.references else {"status": "not_run_no_historical_reference", "matches_tolerance": None})
    del x, xt, predictions, h3_target
    gc.collect()

    # H4: delta in float32, all sites, fixed 5% holdout; one arm with climate and one without.
    scale32 = np.array([10.90645, 3.39567], np.float32)
    transformed = {s: affine_initial(test[s]) for s in SCENARIOS}
    baseline = {s: transformed[s][:, :, :2] / scale32 for s in SCENARIOS}
    h4_target = ((np.asarray(yd[:, :, 40, :2]) - y0[:, :, :2]) / scale32).reshape(-1, 2).astype(np.float32)
    hold_sites = np.random.default_rng(0).random(y0.shape[0]) < .05
    np.save(output / "h4_holdout_sites.npy", hold_sites)
    climate = np.concatenate([climate_features(np.asarray(xa[start:start + 4000], np.float32))
                              for start in range(0, y0.shape[0], 4000)])
    test_climate = {s: climate_features(np.asarray(np.load(data / f"test_xann_{s}.npy", mmap_mode="r"), np.float32)) for s in SCENARIOS}
    release_mapped_pages(yd, xa)
    for name, with_climate in (("L3_aff", True), ("L3_nc", False)):
        x = features(y0, climate if with_climate else None, "h4")
        xt = {s: features(transformed[s], test_climate[s] if with_climate else None, "h4") for s in SCENARIOS}
        predictions = fit_pair("h4", name, x, h4_target, np.repeat(hold_sites, 15), xt, baseline, output, records, args.resume)
        predictions[..., 0] = np.clip(predictions[..., 0], 0, 35 / scale32[0])
        predictions[..., 1] = np.clip(predictions[..., 1], 0, None)
        np.save(output / f"{name}.npy", predictions)
        comparisons[name] = (compare(predictions, args.references / f"{name}.npy", args.tolerance)
                             if args.references else {"status": "not_run_no_historical_reference", "matches_tolerance": None})
        del x, xt, predictions
        gc.collect()
    report = {"status": "complete", "source": "Frozen historical H2/H3/H4 recipes",
              "all_historical_arrays_match_tolerance": (all(c["matches_tolerance"] for c in comparisons.values()) if args.references else None),
              "comparisons": comparisons, "models": records,
              "thread_policy": ("frozen_model_config" if MODEL_RECIPES else ("historical" if HISTORICAL_THREADS else "bounded_two")),
              "threads_per_saved_model": {item["name"] + "_" + item["target"]: item["parameters"]["n_jobs"] for item in records},
              "known_difference_from_original_recipe": ("Original thread counts restored for refitted models; previously exact no-climate models may retain two threads." if HISTORICAL_THREADS else "Thread cap changed from H2=6/H3=3/H4=3 to 2; model hyperparameters and split RNG preserved."),
              "lightgbm": lgb.__version__, "numpy": np.__version__,
              "seconds": time.monotonic() - started,
              "script_sha256": digest(__file__),
              "scope": "Eight boosters and preprocessing restored; neural ensemble and HRC weights are separate tasks."}
    if os.name != "nt":
        import resource
        report["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    write_json(output / "booster_recovery_report.json", report)
    print(json.dumps(report, indent=2), flush=True)

def infer(args):
    model_root = args.model_root
    metadata = json.loads((model_root / "booster_recovery_report.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("The saved model bundle is incomplete.")
    for model in metadata["models"]:
        path = model_root / Path(model["model_path"]).name
        if digest(path) != model["sha256"]:
            raise ValueError(f"Model fingerprint mismatch: {path}.")
    quantiles = np.load(model_root / "quantile_map.npz")
    test = {s: np.load(args.data / f"{s}_test_y0.npy") for s in SCENARIOS}
    mapped = {s: map_initial(test[s], quantiles["quantile_test"], quantiles["quantile_train"]) for s in SCENARIOS}
    scaled = np.array([10.90645, 3.39567], np.float64)
    transformed = {s: affine_initial(test[s]) for s in SCENARIOS}
    scale32 = scaled.astype(np.float32)
    climates = {s: climate_features(np.asarray(np.load(args.data / f"test_xann_{s}.npy", mmap_mode="r"), np.float32)) for s in SCENARIOS}
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("H2", "H3", "L3_aff", "L3_nc"):
        result = np.zeros((2, test[SCENARIOS[0]].shape[0], 15, 2), np.float64 if name == "H2" else np.float32)
        for variable, label in enumerate(("height", "agb")):
            model = lgb.Booster(model_file=str(model_root / f"{name}_{label}.txt"))
            for index, scenario in enumerate(SCENARIOS):
                if name in ("H2", "H3"):
                    x = features(mapped[scenario], climates[scenario] if name == "H3" else None)
                else:
                    x = features(transformed[scenario], climates[scenario] if name == "L3_aff" else None, "h4")
                prediction = model.predict(x, num_threads=2).reshape(result.shape[1], 15)
                if name.startswith("L3"):
                    prediction = transformed[scenario][:, :, variable] / scale32[variable] + prediction
                result[index, :, :, variable] = prediction
                del x
        tag = {"H2": "L_map", "H3": "L2_map"}.get(name, name)
        if name == "H2":
            result *= scaled
        if name.startswith("L3"):
            result[..., 0] = np.clip(result[..., 0], 0, 35 / scale32[0])
            result[..., 1] = np.clip(result[..., 1], 0, None)
        np.save(args.output / f"{tag}.npy", result)
        item = {"mode": "saved_weights_inference", "training_performed": False,
                "training_targets_loaded": False, "prediction_references_loaded": bool(args.verify_recovery),
                "output_sha256": digest(args.output / f"{tag}.npy"),
                "shape": list(result.shape), "dtype": str(result.dtype)}
        if args.verify_recovery:
            item["verification"] = compare(result, model_root / f"{tag}.npy", 0.0)
            if not item["verification"]["exact_array_match"]:
                raise RuntimeError(f"Saved-weight inference does not match recovered predictions: {tag}.")
        write_json(args.output / f"{tag}_replay.json", item)
        print(tag, json.dumps(item), flush=True)
    print("Saved-weight inference finished without training or loading training targets.", flush=True)

def smoke(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    y = rng.uniform(0, 10, (4, 15, 7)).astype(np.float32)
    c = rng.uniform(-1, 1, (4, 222)).astype(np.float32)
    equivalence = {}
    for family in ("h2", "h4"):
        for climate in (None, c):
            n = y.shape[0]
            age = np.broadcast_to(np.array(AGES, np.float32)[None, :, None], (n, 15, 1))
            if family == "h2":
                blocks = [age, np.log(age), y, anchor(y), np.repeat(y.reshape(n, 1, -1), 15, 1)]
            else:
                blocks = [age, np.log(age), y, anchor(y)[:, :, :2],
                          np.repeat(y[:, :, :2].reshape(n, 1, -1), 15, 1),
                          y[:, :, 0].max(1, keepdims=True)[:, :, None] - y[:, :, :1]]
            if climate is not None:
                blocks.append(np.repeat(climate[:, None, :], 15, 1))
            old = np.concatenate(blocks, 2).reshape(n * 15, -1).astype(np.float32)
            new = features(y, climate, family)
            key = family + ("_climate" if climate is not None else "_state")
            equivalence[key] = bool(np.array_equal(old, new))
            if not equivalence[key]:
                raise AssertionError(f"Feature recipe mismatch: {key}.")
    x = rng.normal(size=(128, 8))
    target = x[:, 0] + .1 * x[:, 1] ** 2
    model = lgb.LGBMRegressor(n_estimators=12, min_child_samples=4, n_jobs=2, verbose=-1, random_state=0)
    model.fit(x, target)
    path = args.output / "smoke_booster.txt"
    model.booster_.save_model(str(path))
    loaded = lgb.Booster(model_file=str(path))
    difference = float(np.abs(model.predict(x) - loaded.predict(x, num_threads=2)).max())
    if difference != 0:
        raise AssertionError("LightGBM save/load changed predictions.")
    report = {"features_exact": equivalence, "booster_roundtrip_difference": difference,
              "lightgbm": lgb.__version__, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "training_rows": len(x), "threads": 2, "smoke_only": True}
    write_json(args.output / "smoke_report.json", report)
    print(json.dumps(report, indent=2))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, help="Private directory containing historical lightgbm 4.6.0.")
    sub = parser.add_subparsers(dest="command", required=True)
    restore = sub.add_parser("recover")
    restore.add_argument("--data", type=Path, required=True)
    restore.add_argument("--references", type=Path, help="Optional archived arrays for a separate recovery comparison.")
    restore.add_argument("--output", type=Path, required=True)
    restore.add_argument("--tolerance", type=float, default=1e-6)
    restore.add_argument("--resume", action="store_true", help="Reuse models with valid saved progress fingerprints.")
    restore.add_argument("--historical-threads", action="store_true", help="Use the authorized historical LightGBM thread counts H2=6, H3/H4=3.")
    restore.add_argument("--model-config", type=Path, help="Frozen per-model parameters, including exact thread and histogram settings.")
    replay = sub.add_parser("infer")
    replay.add_argument("--data", type=Path, required=True)
    replay.add_argument("--model-root", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--verify-recovery", action="store_true", help="Separate optional check against the recovery predictions; omitted for weights-only inference.")
    check = sub.add_parser("smoke")
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.deps:
        sys.path.insert(0, str(args.deps))
    global np, lgb, HISTORICAL_THREADS, MODEL_RECIPES
    HISTORICAL_THREADS = getattr(args, "historical_threads", False)
    model_config = getattr(args, "model_config", None)
    MODEL_RECIPES = json.loads(model_config.read_text()) if model_config else {}
    import numpy as np
    import lightgbm as lgb
    {"recover": recover, "infer": infer, "smoke": smoke}[args.command](args)

if __name__ == "__main__":
    main()
