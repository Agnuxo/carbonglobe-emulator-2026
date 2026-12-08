"""Recover historical neural and reservoir weights in a new output directory.

This runner uses frozen original numerical modules and saves every model before
inference. It compares outputs with historical predictions and never submits CSVs.
GPU execution is deliberately opt-in and protected by the shared GPU lock.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

AGES = [1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500]
SCENARIOS = ["ssp126", "ssp585"]
BAD = list(range(8, 32)) + [135]
GPU_UUID = "GPU-d60d12af-82b8-9913-7a5e-1177e774dafa"

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)

def compare(value, path, tolerance):
    if not path.exists():
        return {"reference": str(path), "status": "missing_reference"}
    expected = np.load(path, mmap_mode="r")
    if value.shape != expected.shape:
        raise ValueError(f"Shape mismatch for {path}: {value.shape} != {expected.shape}")
    difference = value.astype(np.float64) - expected.astype(np.float64)
    maximum = float(np.abs(difference).max())
    return {"reference": str(path), "reference_sha256": digest(path),
            "maximum_absolute_difference": maximum,
            "mean_squared_difference": float(np.mean(difference ** 2)),
            "tolerance": tolerance, "matches_tolerance": maximum <= tolerance,
            "exact_array_match": bool(np.array_equal(value, expected))}

def prepare_workspace(args):
    """Create private links so frozen modules cannot write into shared data."""
    args.output.mkdir(parents=True, exist_ok=True)
    work = args.output / "input_links"
    work.mkdir(exist_ok=True)
    required = ("train_y0.npy", "train_ydec.npy", "train_xann.npy", "data_stats.npz",
                "ssp126_test_y0.npy", "ssp585_test_y0.npy",
                "test_xann_ssp126.npy", "test_xann_ssp585.npy")
    for name in required:
        source, target = args.data / name, work / name
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise ValueError(f"Existing link points to a different dataset: {target}")
        elif target.exists():
            raise FileExistsError(target)
        else:
            target.symlink_to(source.resolve())
    write_json(work / "bad_channels.json", BAD)
    os.environ["WORK_DIR"] = str(work)
    os.environ["CG_DIR"] = str(work)
    os.environ["COMP_DIR"] = str(work)
    os.environ["HRC_SRC"] = str(args.reservoir_source)
    sys.path.insert(0, str(args.legacy_source))
    sys.path.insert(0, str(args.reservoir_source))
    return work

def save_preprocessing(work, output):
    """Store every fitted normalisation parameter required at inference time."""
    statistics = np.load(work / "data_stats.npz")
    xm = statistics["x_mean"].astype(np.float32)
    xs = (statistics["x_std"] + 1e-10).astype(np.float32)
    ym = statistics["y_mean"].astype(np.float32)
    ys = (statistics["y_std"] + 1e-10).astype(np.float32)
    xa = np.load(work / "train_xann.npy", mmap_mode="r")
    sample = np.asarray(xa[::97], np.float32)
    anomaly_sd = (sample - sample.mean(1, keepdims=True)).std((0, 1)) + 1e-6
    yd = np.load(work / "train_ydec.npy", mmap_mode="r")
    z = (np.asarray(yd[::211], np.float32).reshape(-1, 7) - ym) / ys
    lower, upper = z.min(0), z.max(0)
    span = upper - lower
    np.savez(output / "dynamics_preprocessing.npz", xm=xm, xs=xs, ym=ym, ys=ys,
             anomaly_sd=anomaly_sd, lower=lower - .25 * span, upper=upper + .25 * span,
             bad=np.array(BAD, np.int64), ages=np.array(AGES),
             scale=np.array([10.90645, 3.39567], np.float64))
    return ym, ys

def neural_predictions(model, prep, bounds, work, device, ymf, ysf):
    """Preserve original chunking, arithmetic and stationary counterfactual."""
    import hrc_onestep
    from nn_onestep import unroll
    ages = torch.as_tensor(hrc_onestep.AGE_COL, device=device)
    ym, ys = (torch.as_tensor(v, device=device) for v in (ymf, ysf))
    scale = np.array([10.90645, 3.39567], np.float64)
    raw_output, stationary_output = [], []
    model.eval()
    with torch.no_grad():
        for scenario in SCENARIOS:
            forcing = np.load(work / f"test_xann_{scenario}.npy", mmap_mode="r")
            initial = np.load(work / f"{scenario}_test_y0.npy")
            raw, stationary = [], []
            for start in range(0, initial.shape[0], 96):
                part = slice(start, min(start + 96, initial.shape[0]))
                x = prep(np.asarray(forcing[part], np.float32))
                y0 = initial[part]
                states = torch.as_tensor(
                    (np.concatenate([y0[:, :, None, :],
                     np.zeros((len(y0), 15, 40, 7), np.float32)], axis=2) - ymf) / ysf,
                    device=device)
                fixed = np.where(np.isin(np.arange(136), BAD)[None, None, :], 0.0, x)
                for destination, values in ((raw, x), (stationary, fixed)):
                    normalised = torch.as_tensor(np.ascontiguousarray(values, dtype=np.float32), device=device)
                    trajectory = unroll(model, normalised, states, ages, 0.0, None, bounds)
                    physical = (trajectory.view(len(y0), 15, 40, 7)[:, :, -1, :2] * ys[:2]
                                + ym[:2]).cpu().numpy()
                    destination.append(physical)
            raw_output.append(np.concatenate(raw, 0) / scale)
            stationary_output.append(np.concatenate(stationary, 0) / scale)
    return np.stack(raw_output), np.stack(stationary_output)

def recover_neural(args, work, ymf, ysf):
    """Repeat the full 24-epoch recipe and save all requested neural seeds."""
    from nn_onestep import Step, Batcher, unroll, year_weights, state_bounds
    from hrc_onestep import forcing_norm, AGE_COL, DEV
    output = args.output / "neural"
    output.mkdir(exist_ok=True)
    all_records = []
    for seed in args.seeds:
        destination = output / f"ens_s{seed}.pt"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite an existing restored model: {destination}")
        torch.manual_seed(seed)
        prep, _ = forcing_norm(True)
        model = Step(144, 512, 3).to(DEV)
        optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        batches = Batcher(prep, ymf, ysf, 96)
        weights = year_weights(0, DEV)
        bounds = state_bounds()
        ages = torch.as_tensor(AGE_COL, device=DEV)
        sites = np.arange(54152)
        steps = len(sites) // 96
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimiser, 2e-3, total_steps=24 * steps, pct_start=.15)
        rng = np.random.default_rng(seed)
        started = time.monotonic()
        epochs = []
        for epoch in range(24):
            permutation = rng.permutation(sites)
            teacher = max(0.0, 1.0 - epoch / 12)
            model.train()
            running = 0.0
            for step in range(steps):
                index = np.sort(permutation[step * 96:(step + 1) * 96])
                forcing, truth = batches.get(index)
                prediction = unroll(model, forcing, truth, ages, teacher, None, bounds)
                loss = ((prediction - truth.reshape(-1, 41, 7)[:, 1:]) ** 2).mean(dim=(0, 2)) @ weights / 40.0
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()
                scheduler.step()
                running += float(loss.detach())
                del forcing, truth, prediction
            epoch_record = {"seed": seed, "epoch": epoch, "teacher": teacher,
                            "loss": running / steps, "seconds": time.monotonic() - started}
            if not np.isfinite(epoch_record["loss"]):
                raise RuntimeError(f"Nonfinite training loss: {epoch_record}")
            epochs.append(epoch_record)
            print(json.dumps(epoch_record), flush=True)
            write_json(output / f"ens_s{seed}_training.json", epochs)
        temporary = destination.with_suffix(".pt.tmp")
        torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, temporary)
        temporary.replace(destination)
        restored = Step(144, 512, 3).to(DEV)
        restored.load_state_dict(torch.load(destination, map_location=DEV, weights_only=True))
        restored.eval()
        for name, tensor in model.state_dict().items():
            if not torch.equal(tensor, restored.state_dict()[name]):
                raise RuntimeError(f"Neural checkpoint tensor changed on reload: {name}")
        del model
        raw, stationary = neural_predictions(restored, prep, bounds, work, DEV, ymf, ysf)
        np.save(output / f"ens_s{seed}_raw.npy", raw)
        np.save(output / f"ens_s{seed}_stat.npy", stationary)
        record = {"seed": seed, "model": destination.name, "sha256": digest(destination),
                  "checkpoint_tensor_roundtrip_exact": True, "seconds": time.monotonic() - started,
                  "raw": compare(raw, args.references / f"ens_s{seed}_raw.npy", args.tolerance),
                  "stationary": compare(stationary, args.references / f"ens_s{seed}_stat.npy", args.tolerance),
                  "recipe": {"hidden": 512, "depth": 3, "input_features": 144, "outputs": 7,
                             "epochs": 24, "teacher_forcing_epochs": 12, "chunk": 96,
                             "sites": 54152, "learning_rate": .002, "weight_decay": .0001,
                             "gradient_norm_limit": 1.0, "schedule": "OneCycleLR", "pct_start": .15}}
        write_json(output / f"ens_s{seed}_recovery.json", record)
        all_records.append(record)
        print(json.dumps(record), flush=True)
        del restored
        torch.cuda.empty_cache()
    return all_records

def recover_reservoir(args, work, ymf, ysf):
    """Recover full-site HRC400 readout and persist all fixed and fitted weights."""
    from hrc_onestep import forcing_norm, build_reservoir, teacher_forced, rollout, AGE_COL, DEV
    output = args.output / "reservoir"
    output.mkdir(exist_ok=True)
    destination = output / "S03_hrc_n400.npz"
    if destination.exists():
        raise FileExistsError(destination)
    prep, _ = forcing_norm(True)
    input_weights, recurrence, leak = build_reservoir(400, 0, .9, .3)
    ages = torch.as_tensor(AGE_COL, device=DEV)
    ym, ys = (torch.as_tensor(v, device=DEV) for v in (ymf, ysf))
    forcing = np.load(work / "train_xann.npy", mmap_mode="r")
    truth = np.load(work / "train_ydec.npy", mmap_mode="r")
    accumulated = [torch.zeros((545, 545), device=DEV, dtype=torch.float64),
                   torch.zeros((545, 7), device=DEV, dtype=torch.float64), 0]
    started = time.monotonic()
    for start in range(0, 54152, 120):
        part = slice(start, min(start + 120, 54152))
        x = torch.as_tensor(prep(np.asarray(forcing[part], np.float32)), device=DEV)
        y = torch.as_tensor((np.asarray(truth[part], np.float32) - ymf) / ysf, device=DEV)
        teacher_forced(x, y, input_weights, recurrence, leak, ages, 1, 40, accumulated)
        if start % 6000 == 0:
            print(json.dumps({"model": "HRC400", "sites": part.stop, "seconds": time.monotonic() - started}), flush=True)
        del x, y
    gram, cross, samples = accumulated
    readout = torch.linalg.solve(
        gram + 10.0 * torch.eye(545, device=DEV, dtype=torch.float64), cross).float()
    np.savez(destination, input_weights=input_weights.cpu().numpy(),
             recurrence=recurrence.cpu().numpy(), leak=leak.cpu().numpy(),
             readout=readout.cpu().numpy(), ages=AGE_COL, ridge=np.array(10.0))
    saved = np.load(destination)
    for name, tensor in (("input_weights", input_weights), ("recurrence", recurrence), ("leak", leak), ("readout", readout)):
        if not np.array_equal(saved[name], tensor.cpu().numpy()):
            raise RuntimeError(f"Reservoir checkpoint tensor mismatch: {name}")
    input_weights, recurrence, leak, readout = (
        torch.as_tensor(saved[name], device=DEV) for name in ("input_weights", "recurrence", "leak", "readout"))
    del accumulated, gram, cross
    outputs = []
    with torch.no_grad():
        for scenario in SCENARIOS:
            x_test = np.load(work / f"test_xann_{scenario}.npy", mmap_mode="r")
            y_initial = np.load(work / f"{scenario}_test_y0.npy")
            predictions = []
            for start in range(0, len(y_initial), 120):
                part = slice(start, min(start + 120, len(y_initial)))
                x = torch.as_tensor(prep(np.asarray(x_test[part], np.float32)), device=DEV)
                y = torch.as_tensor((y_initial[part] - ymf) / ysf, device=DEV)
                trajectory = rollout(x, y, readout, input_weights, recurrence, leak, ages)
                predictions.append((trajectory[:, :, -1, :2] * ys[:2] + ym[:2]).cpu().numpy())
            outputs.append(np.concatenate(predictions, 0) / np.array([10.90645, 3.39567]))
    prediction = np.maximum(np.stack(outputs), 0)
    np.save(output / "S03_hrc_n400.npy", prediction)
    record = {"model": destination.name, "sha256": digest(destination), "seconds": time.monotonic() - started,
              "samples": samples, "checkpoint_tensor_roundtrip_exact": True,
              "historical_comparison": compare(prediction, args.references / "S03_hrc_n400.npy", args.tolerance),
              "recipe": {"size": 400, "seed": 0, "spectral_radius": .9, "leak": .3,
                         "ridge": 10.0, "chunk": 120, "square_features": False,
                         "sites": 54152, "year_first": 1, "year_last": 40}}
    write_json(output / "reservoir_recovery.json", record)
    print(json.dumps(record), flush=True)
    return record

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--reservoir-source", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--components", choices=("all", "neural", "reservoir"), default="all")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--gpu-uuid", default=GPU_UUID)
    parser.add_argument("--lock", type=Path, default=Path("/srv/ai-data-250-a/ieee-carbon/gpu1_ieee.lock"))
    parser.add_argument("--execute", action="store_true", help="Explicitly launch the restoration fit after review.")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "plan_only", "components": args.components,
                          "seeds": args.seeds, "gpu_uuid": args.gpu_uuid,
                          "estimated_minutes": "Approximately 30-60 for three seeds plus HRC; hardware dependent.",
                          "historical_torch": "2.14.1+cu130", "output": str(args.output)}, indent=2))
        return
    if args.output.resolve() == args.data.resolve() or args.data.resolve() in args.output.resolve().parents:
        raise ValueError("Output must be outside the source data directory.")
    if args.gpu_uuid != GPU_UUID:
        raise ValueError("This restoration runner is restricted to the dedicated, agreed GPU UUID.")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import fcntl
    lock = args.lock.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("The dedicated GPU is locked by another run; no model was launched.")
    work = prepare_workspace(args)
    global np, torch
    import numpy as np
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible dedicated CUDA GPU is required.")
    precision = {"allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                 "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                 "float32_matmul_precision": torch.get_float32_matmul_precision(),
                 "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                 "cudnn_deterministic": torch.backends.cudnn.deterministic,
                 "cudnn_benchmark": torch.backends.cudnn.benchmark,
                 "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    historical_precision = {"allow_tf32_matmul": False, "allow_tf32_cudnn": True,
                            "float32_matmul_precision": "highest", "deterministic_algorithms": False,
                            "cudnn_deterministic": False, "cudnn_benchmark": False,
                            "cublas_workspace_config": None}
    if precision != historical_precision:
        raise RuntimeError(f"Numerical runtime flags differ from the observed historical defaults: {precision}")
    sources = {str(path.relative_to(args.legacy_source)): digest(path)
               for path in args.legacy_source.glob("*.py")}
    environment = {"torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
                   "gpu_name": torch.cuda.get_device_name(0), "gpu_uuid": args.gpu_uuid,
                   "historical_torch": "2.14.1+cu130",
                   "historical_runtime_scope": "NN seeds 2/3/4 job log; original HRC runtime not independently confirmed.",
                   "precision": precision, "chunks": {"neural": 96, "reservoir": 120},
                   "torch_version_matches_historical": torch.__version__ == "2.14.1+cu130",
                   "sources_sha256": sources,
                   "reservoir_package_sha256": {str(path.relative_to(args.reservoir_source)): digest(path)
                                               for path in sorted(args.reservoir_source.rglob("*.py"))},
                   "input_data_sha256": {path.name: digest(path) for path in sorted(work.iterdir())
                                         if path.is_file() and path.suffix in (".npy", ".npz", ".json")},
                   "runner_sha256": digest(__file__),
                   "note": "Same recipe is not an identity guarantee across hardware, kernels or versions."}
    write_json(args.output / "recovery_environment.json", environment)
    ymf, ysf = save_preprocessing(work, args.output)
    result = {"environment": environment}
    if args.components in ("all", "neural"):
        result["neural"] = recover_neural(args, work, ymf, ysf)
    if args.components in ("all", "reservoir"):
        result["reservoir"] = recover_reservoir(args, work, ymf, ysf)
    result["status"] = "complete"
    write_json(args.output / "dynamics_recovery_report.json", result)
    print("Restoration completed. Read comparisons before asserting historical agreement.", flush=True)

if __name__ == "__main__":
    main()
