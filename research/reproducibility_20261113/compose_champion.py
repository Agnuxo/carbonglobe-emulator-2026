"""Compose the frozen historical S1109 recipe from newly inferred primitives.

The command requires manifests from actual saved-weight inference and never opens
historical prediction files. Historical CSVs belong only in a separate verifier.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pandas as pd

AGES = np.array([1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500])
SCENARIOS = ["ssp126", "ssp585"]
SCALE = np.array([10.90645, 3.39567], np.float64)
C15_WEIGHTS = [0.5142735622832454, 0.2667419698371031, 0.21898446787965148]
C20_WEIGHTS = {
    "C18_L3nc": 0.059123986927643736,
    "C17_L3aff": 0.025405027620882415,
    "C16_L2map": 0.05211903554981096,
    "C15_stack3": 0.8110523041209537,
    "C13_Emap_raw": 0.002418905183271288,
    "C04_pervar_h0.3_a0.45": 0.04988074059743794,
}

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def positive(values):
    return np.maximum(values, 0.0)

def cap(values):
    result = values.copy()
    result[..., 0] = np.clip(result[..., 0], 0.0, 35.0 / SCALE[0])
    result[..., 1] = np.maximum(result[..., 1], 0.0)
    return result

def csv_numeric_roundtrip(values):
    """Preserve the historical intermediate CSV writer/parser rounding in memory.

    The historical writers explicitly promoted H3/H4 arrays to float64 before
    serialization. This uses generated numeric values, not historical CSV files.
    """
    shape = values.shape
    values = values.astype(np.float64)
    buffer = io.StringIO()
    pd.DataFrame({"height": values[..., 0].ravel(),
                  "agb": values[..., 1].ravel()}).to_csv(buffer, index=False)
    buffer.seek(0)
    return pd.read_csv(buffer)[["height", "agb"]].to_numpy().reshape(shape)

def age_interpolation():
    log_age = np.log(AGES.astype(float))
    future = np.log(AGES.astype(float) + 40)
    upper = np.searchsorted(log_age, future).clip(1, 14)
    lower = upper - 1
    weight = ((future - log_age[lower]) / (log_age[upper] - log_age[lower])).clip(0, 1)
    return lower, upper, weight

def age_anchor(initial):
    lower, upper, weight = age_interpolation()
    return (initial[:, :, lower, :2] * (1-weight)[None, None, :, None]
            + initial[:, :, upper, :2] * weight[None, None, :, None]) / SCALE

def back_map(physical, quantiles):
    """Return H2 predictions through the age-interpolated forward quantile map."""
    lower, upper, weight = age_interpolation()
    result = np.empty_like(physical)
    train, test = quantiles["quantile_train"], quantiles["quantile_test"]
    jitter = np.arange(train.shape[-1]) * 1e-9
    for age in range(15):
        for variable in range(2):
            values = physical[:, :, age, variable].ravel()
            low = np.interp(values, np.maximum.accumulate(train[lower[age], variable] + jitter),
                            test[lower[age], variable])
            high = np.interp(values, np.maximum.accumulate(train[upper[age], variable] + jitter),
                             test[upper[age], variable])
            result[:, :, age, variable] = ((1-weight[age])*low + weight[age]*high).reshape(physical.shape[:2])
    return result / SCALE

def build_components(initial, temperature, primitives, affine, quantiles):
    """Implement the independently audited 24-component arithmetic contract."""
    shape = initial.shape[:3] + (2,)
    for name, value in primitives.items():
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid primitive shape or finite-value contract: {name}")
    result = {}
    def put(name, value):
        result[name] = csv_numeric_roundtrip(value)
        return result[name]
    anchor = age_anchor(initial.astype(float))
    neural = primitives["S06_nn_clamp_raw"]
    stationary = primitives["S06_nn_clamp_stat"]
    reservoir = primitives["S03_hrc_n400"]
    put("P2_anchor_raw", positive(anchor))
    put("S06_nn_clamp", positive(neural))
    put("C01_anchor_affine", positive(anchor * affine[None, None, :, :, 0] + affine[None, None, :, :, 1]))
    put("C02_delta_v2", positive(anchor + neural - stationary))
    put("C_blend_v2_w0.3", positive(.7*anchor + .3*neural))
    put("C03_blend_twoemu_w0.3", positive(.7*anchor + .15*neural + .15*reservoir))
    for wh, wa, name in ((.3, .45, "C04_pervar_h0.3_a0.45"),
                         (.45, .3, "C04_pervar_h0.45_a0.3")):
        weight = np.array([wh, wa])
        put(name, positive((1-weight)*anchor + weight*neural))
    age_weight = (.2 + .2*np.log(AGES.astype(float))/np.log(500.0))[None, None, :, None]
    put("C05_perage_0.2to0.4", positive((1-age_weight)*anchor + age_weight*neural))
    residual = np.abs(stationary-anchor)
    tau = float(np.median(residual))
    weight = 1 / (1 + (residual/max(tau, 1e-12))**2)
    weight = np.clip(weight*(.309/float(weight.mean())), 0, 1)
    put("C06_selfcal_w0.309_s1", positive((1-weight)*anchor + weight*neural))
    ensemble = np.mean([neural, primitives["ens_s2_raw"], primitives["ens_s3_raw"], primitives["ens_s4_raw"]], axis=0)
    put("C07_ens4_w0.309", positive((1-.309)*anchor + .309*ensemble))
    put("C10_Lmap", positive(primitives["L_map"]/SCALE))
    put("C11_Lmap_back", back_map(primitives["L_map"], quantiles))
    put("C13_Emap_raw", positive(primitives["E_map_raw"]/SCALE))
    put("C15_stack3", sum(weight*result[name] for weight, name in
                         zip(C15_WEIGHTS, ("P2_anchor_raw", "C13_Emap_raw", "C10_Lmap"))))
    for name, primitive in (("C16_L2map", "L2_map"), ("C17_L3aff", "L3_aff"),
                             ("C18_L3nc", "L3_nc"), ("C19_Eaff", "E_aff_raw")):
        put(name, positive(primitives[primitive]))
    base = put("C20_stack", cap(sum(weight*result[name] for name, weight in C20_WEIGHTS.items())))
    corrected = ((initial.astype(float)-np.array([-.900947, -.401412, -.532395, .117938, .259026, .127815, .084656]))
                 /np.array([.876341, .876, .8413, .954, .844, .8438, .8588]))[..., :2]
    corrected[..., 0] = np.clip(corrected[..., 0], 0, 35)
    corrected[..., 1] = np.maximum(corrected[..., 1], 0)
    growth = base-corrected/SCALE
    change = temperature[:, :, 30:].mean(2)-temperature[:, :, :10].mean(2)
    standardised = ((change-change.mean())/(change.std()+1e-12))[:, :, None, None]
    directions = (
        ("D01_crece_joven", growth*(AGES<=30)[None, None, :, None], 1),
        ("D02_crece_viejo", growth*(AGES>=100)[None, None, :, None], -1),
        ("D03_crece_medio", growth*((AGES>=50)&(AGES<=70))[None, None, :, None], 1),
        ("D04_crece_x_calentamiento", growth*standardised, 1),
    )
    steps = {}
    for name, direction, sign in directions:
        energy = float(np.mean(direction**2))
        if energy <= 0:
            raise ValueError(f"The frozen direction has zero energy: {name}")
        step = sign*np.sqrt(.003/energy)
        put(name, cap(base+step*direction))
        steps[name] = float(step)
    return result, {"selfcal_tau": tau, "direction_steps": steps,
                    "C20_dropped_weight_threshold": 1e-14,
                    "C20_historical_dropped_term_bound": 1.0370317180963492e-15}

def combine(components, specification):
    """Keep original affine-around-D01 summation and the final physical cap."""
    names = [Path(item["filename"]).stem for item in specification["components"]]
    weights = np.array([item["weight"] for item in specification["components"]], np.float64)
    base_name = Path(specification["base_component"]).stem
    if set(names) != set(components):
        raise ValueError("The 24 frozen component names do not match the generated components.")
    base = components[base_name]
    other = [index for index, name in enumerate(names) if name != base_name]
    directions = np.stack([components[names[index]]-base for index in other], axis=-1)
    return cap(base+directions@weights[other])

def canonical_ids(sites=6171):
    return [f"{scenario}_{site}_{age}" for scenario in SCENARIOS for site in range(sites) for age in AGES]

def frame_from_array(values, template):
    ids = canonical_ids(values.shape[1])
    frame = pd.DataFrame({"id": ids, "height": values[..., 0].ravel(), "agb": values[..., 1].ravel()})
    if not frame["id"].is_unique or not template["id"].is_unique:
        raise ValueError("IDs must be unique.")
    output = template[["id"]].merge(frame, on="id", how="left", sort=False, validate="one_to_one")
    if len(output) != 185130 or output.isna().any().any():
        raise ValueError("The official template coverage contract failed.")
    if not np.isfinite(output[["height", "agb"]].to_numpy()).all():
        raise ValueError("Nonfinite final predictions.")
    return output

def load_verified_primitives(args):
    """Require outputs tied by hashes to the preceding saved-weight inference."""
    manifest = json.loads((args.dynamics_predictions/"dynamics_inference_manifest.json").read_text())
    if manifest["mode"] != "saved_weights_inference" or manifest["training_performed"] or manifest["max_sites"] != 0:
        raise ValueError("A complete, no-training dynamics inference manifest is required.")
    primitive_names = ["S06_nn_clamp_raw", "S06_nn_clamp_stat", "ens_s2_raw", "ens_s3_raw",
                       "ens_s4_raw", "E_map_raw", "E_aff_raw", "S03_hrc_n400"]
    values, fingerprints = {}, {}
    for name in primitive_names:
        path = args.dynamics_predictions/f"{name}.npy"
        if digest(path) != manifest["primitives"][name]["output_sha256"]:
            raise ValueError(f"Fresh dynamics output fingerprint mismatch: {name}")
        values[name] = np.load(path)
        fingerprints[name] = digest(path)
    for name in ("L_map", "L2_map", "L3_aff", "L3_nc"):
        check = json.loads((args.booster_predictions/f"{name}_replay.json").read_text())
        if check["mode"] != "saved_weights_inference" or check["training_performed"] or check["prediction_references_loaded"]:
            raise ValueError(f"A no-training, weights-only booster inference manifest is required: {name}")
        path = args.booster_predictions/f"{name}.npy"
        if digest(path) != check["output_sha256"]:
            raise ValueError(f"Fresh booster output fingerprint mismatch: {name}")
        values[name] = np.load(path)
        fingerprints[name] = digest(path)
    return values, fingerprints

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--booster-predictions", type=Path, required=True)
    parser.add_argument("--dynamics-predictions", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--emit-components", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    primitives, fingerprints = load_verified_primitives(args)
    initial = np.stack([np.load(args.data/f"{scenario}_test_y0.npy") for scenario in SCENARIOS])
    temperature = np.stack([np.asarray(np.load(args.data/f"test_xann_{scenario}.npy", mmap_mode="r")[:, :, 0], float)
                            for scenario in SCENARIOS])
    affine = np.load(args.model_root/"C01_affine_coefficients.npy")
    quantiles = np.load(args.model_root/"quantile_map.npz")
    specification = json.loads(args.composition.read_text())
    components, details = build_components(initial, temperature, primitives, affine, quantiles)
    prediction = combine(components, specification)
    template = pd.read_csv(args.data/"sample_submission.csv")
    destination = args.output/"S1109_restored_candidate.csv"
    frame_from_array(prediction, template).to_csv(destination, index=False)
    if args.emit_components:
        folder = args.output/"components"
        folder.mkdir(exist_ok=True)
        for name, values in components.items():
            frame_from_array(values, template).to_csv(folder/f"{name}.csv", index=False)
    report = {"status": "complete", "mode": "frozen_composition_of_saved_weight_inference",
              "historical_prediction_files_loaded": False, "training_performed": False,
              "historical_identity": "Not asserted; run the separate final comparison.",
              "rows": 185130, "output": str(destination), "output_sha256": digest(destination),
              "composition_sha256": digest(args.composition), "primitive_sha256": fingerprints,
              "numpy": np.__version__, "pandas": pd.__version__, "details": details}
    (args.output/"composition_inference_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
