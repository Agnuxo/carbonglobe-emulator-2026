"""Infer CarbonGlobe neural and reservoir primitives from saved weights only.

No training targets, optimiser, fitting routine or historical prediction file is
opened by inference. Outputs retain the exact historical units and float casts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

AGES = [1, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500]
SCENARIOS = ["ssp126", "ssp585"]
OFF = [-0.900947, -0.401412, -0.532395, 0.117938, 0.259026, 0.127815, 0.084656]
FACTOR = [0.876341, 0.876, 0.8413, 0.9540, 0.8440, 0.8438, 0.8588]
GPU_UUID = "GPU-d60d12af-82b8-9913-7a5e-1177e774dafa"

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def prepare_forcing(raw, parameters, stationary=False):
    """Apply training normalisation and per-record anomalies of shifted drivers."""
    bad = parameters["bad"]
    output = (raw - parameters["xm"]) / parameters["xs"]
    output[:, :, bad] = ((raw[:, :, bad] - raw[:, :, bad].mean(1, keepdims=True))
                         / parameters["anomaly_sd"][bad])
    if stationary:
        output[:, :, bad] = 0.0
    return output

def initial_state(raw, mode, quantiles=None):
    """Decode test initial conditions using the frozen map requested by a primitive."""
    if mode == "raw":
        return raw
    if mode == "map":
        if quantiles is None:
            raise ValueError("The quantile decoder parameters are required.")
        result = np.empty_like(raw)
        for age in range(15):
            for variable in range(7):
                result[:, age, variable] = np.interp(
                    raw[:, age, variable], quantiles["quantile_test"][age, variable],
                    quantiles["quantile_train"][age, variable])
        return result
    if mode == "affine":
        result = (raw - np.array(OFF, np.float32)) / np.array(FACTOR, np.float32)
        for variable in (0, 1, 2, 3, 6):
            result[..., variable] = np.maximum(result[..., variable], 0)
        result[..., 0] = np.minimum(result[..., 0], 35)
        return result.astype(np.float32)
    raise ValueError(f"Unknown initial-state decoder: {mode}")

def make_model():
    class Step(torch.nn.Module):
        """The original residual network with state-dictionary-compatible names."""
        def __init__(self):
            super().__init__()
            layers, size = [], 144
            for _ in range(3):
                layers.extend([torch.nn.Linear(size, 512), torch.nn.GELU()])
                size = 512
            self.body = torch.nn.Sequential(*layers)
            self.head = torch.nn.Linear(size, 7)

        def forward(self, inputs):
            return self.head(self.body(inputs))
    return Step()

def neural_final(model, forcing, initial, parameters, device):
    """Roll a saved residual network forward for exactly 40 annual steps."""
    sites = initial.shape[0]
    ym = torch.as_tensor(parameters["ym"], device=device)
    ys = torch.as_tensor(parameters["ys"], device=device)
    lower = torch.as_tensor(parameters["lower"], device=device)
    upper = torch.as_tensor(parameters["upper"], device=device)
    age_column = torch.as_tensor(np.array(AGES, np.float32) / 500.0, device=device)
    x = torch.as_tensor(forcing, device=device)
    expanded = x.unsqueeze(1).expand(sites, 15, 40, 136).reshape(sites * 15, 40, 136)
    state = torch.as_tensor((initial - parameters["ym"]) / parameters["ys"], device=device).reshape(sites * 15, 7)
    ages = age_column.view(1, 15, 1).expand(sites, 15, 1).reshape(sites * 15, 1)
    with torch.no_grad():
        for year in range(40):
            state = torch.clamp(state + model(torch.cat([expanded[:, year], state, ages], 1)), lower, upper)
        physical = state.view(sites, 15, 7)[:, :, :2] * ys[:2] + ym[:2]
    return physical.cpu().numpy()

def reservoir_final(weights, forcing, initial, parameters, device):
    """Use saved reservoir matrices and readout; no reservoir reconstruction is needed."""
    sites = initial.shape[0]
    wi, wr, leak, readout = (torch.as_tensor(weights[name], device=device)
                            for name in ("input_weights", "recurrence", "leak", "readout"))
    x = torch.as_tensor(forcing, device=device)
    expanded = x.unsqueeze(1).expand(sites, 15, 40, 136).reshape(sites * 15, 40, 136)
    ages = torch.as_tensor(weights["ages"], device=device).view(1, 15, 1).expand(sites, 15, 1).reshape(sites * 15, 1)
    state = torch.as_tensor((initial - parameters["ym"]) / parameters["ys"], device=device).reshape(sites * 15, 7)
    reservoir = torch.zeros((sites * 15, wr.shape[0]), device=device)
    ones = torch.ones((sites * 15, 1), device=device)
    with torch.no_grad():
        for year in range(40):
            inputs = torch.cat([expanded[:, year], state, ages], 1)
            reservoir = (1.0 - leak) * reservoir + leak * torch.tanh(inputs @ wi + reservoir @ wr)
            state = torch.cat([reservoir, inputs, ones], 1) @ readout
        ym = torch.as_tensor(parameters["ym"][:2], device=device)
        ys = torch.as_tensor(parameters["ys"][:2], device=device)
        physical = state.view(sites, 15, 7)[:, :, :2] * ys + ym
    return physical.cpu().numpy()

def run_neural(args, parameters, quantiles):
    """Export original, quantile-decoded and affine-decoded neural primitives."""
    model_files = {1: args.seed1}
    model_files.update({seed: args.dynamics_root / "neural" / f"ens_s{seed}.pt" for seed in (2, 3, 4)})
    records = {}
    for seed in args.seeds:
        path = model_files[seed]
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved neural weights for seed {seed}: {path}")
        model = make_model().to(args.device)
        model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
        model.eval()
        modes = [("raw", False), ("raw", True)]
        if seed == 1:
            modes.extend([("map", False), ("affine", False)])
        for decoder, stationary in modes:
            # H2/H4 explicitly ran decoded-state variants on CPU in the original recipe.
            primitive_device = "cpu" if decoder in ("map", "affine") else args.device
            model = model.to(primitive_device)
            outputs = []
            for scenario in SCENARIOS:
                forcing = np.load(args.data / f"test_xann_{scenario}.npy", mmap_mode="r")
                initial = np.load(args.data / f"{scenario}_test_y0.npy")
                if args.max_sites:
                    initial = initial[:args.max_sites]
                initial = initial_state(initial, decoder, quantiles)
                predictions = []
                for start in range(0, len(initial), 96):
                    part = slice(start, min(start + 96, len(initial)))
                    normalised = prepare_forcing(np.asarray(forcing[part], np.float32), parameters, stationary)
                    predictions.append(neural_final(model, normalised, initial[part], parameters, primitive_device))
                physical = np.concatenate(predictions, 0)
                if decoder == "affine":
                    # H4 deliberately used float32 submission scaling.
                    values = physical / np.array([10.90645, 3.39567], np.float32)
                elif decoder == "map":
                    # H2 stored physical float32 before its CSV writer divided by float64.
                    values = physical
                else:
                    values = physical / np.array([10.90645, 3.39567], np.float64)
                outputs.append(values)
            if decoder == "map":
                name, units = "E_map_raw", "physical"
            elif decoder == "affine":
                name, units = "E_aff_raw", "submission"
            else:
                suffix = "stat" if stationary else "raw"
                name = f"S06_nn_clamp_{suffix}" if seed == 1 else f"ens_s{seed}_{suffix}"
                units = "submission"
            array = np.stack(outputs)
            np.save(args.output / f"{name}.npy", array)
            records[name] = {"weights": str(path), "weights_sha256": digest(path),
                             "shape": list(array.shape), "dtype": str(array.dtype), "units": units,
                             "decoder": decoder, "stationary": stationary, "execution_device": primitive_device,
                             "output_sha256": digest(args.output / f"{name}.npy")}
            print(json.dumps({name: records[name]}), flush=True)
        del model
    return records

def run_reservoir(args, parameters):
    path = args.dynamics_root / "reservoir" / "S03_hrc_n400.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved reservoir weights: {path}")
    weights = np.load(path)
    outputs = []
    for scenario in SCENARIOS:
        forcing = np.load(args.data / f"test_xann_{scenario}.npy", mmap_mode="r")
        initial = np.load(args.data / f"{scenario}_test_y0.npy")
        if args.max_sites:
            initial = initial[:args.max_sites]
        predictions = []
        for start in range(0, len(initial), 120):
            part = slice(start, min(start + 120, len(initial)))
            normalised = prepare_forcing(np.asarray(forcing[part], np.float32), parameters)
            predictions.append(reservoir_final(weights, normalised, initial[part], parameters, args.device))
        outputs.append(np.concatenate(predictions, 0) / np.array([10.90645, 3.39567], np.float64))
    array = np.maximum(np.stack(outputs), 0)
    destination = args.output / "S03_hrc_n400.npy"
    np.save(destination, array)
    return {"S03_hrc_n400": {"weights": str(path), "weights_sha256": digest(path),
                              "shape": list(array.shape), "dtype": str(array.dtype),
                              "units": "submission", "output_sha256": digest(destination)}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--preprocessing", type=Path, required=True)
    parser.add_argument("--quantiles", type=Path, required=True)
    parser.add_argument("--seed1", type=Path, required=True)
    parser.add_argument("--dynamics-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=(1, 2, 3, 4), default=[1, 2, 3, 4])
    parser.add_argument("--components", choices=("all", "neural", "reservoir"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--execution-mode", choices=("portable", "mission"), default="portable",
                        help="Portable uses the organizer hardware; mission enforces the shared workspace UUID and lock.")
    parser.add_argument("--cuda-index", type=int, default=0, help="Visible CUDA device index in portable mode.")
    parser.add_argument("--gpu-uuid", default=GPU_UUID)
    parser.add_argument("--lock", type=Path, default=Path("/srv/ai-data-250-a/ieee-carbon/gpu1_ieee.lock"))
    parser.add_argument("--max-sites", type=int, default=0, help="Optional reduced inference verification; 0 means all sites.")
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.execution_mode == "mission":
        if args.gpu_uuid != GPU_UUID or args.cuda_index != 0:
            raise ValueError("Mission mode requires the agreed dedicated GPU UUID and visible index zero.")
        canonical_lock = Path("/srv/ai-data-250-a/ieee-carbon/gpu1_ieee.lock").resolve()
        if args.lock.resolve() != canonical_lock:
            raise ValueError("Mission mode requires the canonical shared GPU lock.")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
        import fcntl
        lock = args.lock.open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.device = "cuda:0"
    else:
        if args.cuda_index < 0:
            raise ValueError("CUDA index must be nonnegative.")
        # Respect the organizer's CUDA_VISIBLE_DEVICES selection; no workspace lock or UUID is required.
        args.device = f"cuda:{args.cuda_index}"
    global np, torch
    import numpy as np
    import torch
    torch.set_num_threads(2)
    if args.device.startswith("cuda") and (not torch.cuda.is_available() or args.cuda_index >= torch.cuda.device_count()):
        raise RuntimeError("The requested visible CUDA device is unavailable.")
    parameters = dict(np.load(args.preprocessing))
    quantiles = dict(np.load(args.quantiles))
    args.output.mkdir(parents=True, exist_ok=True)
    records = {}
    if args.components in ("all", "neural"):
        records.update(run_neural(args, parameters, quantiles))
    if args.components in ("all", "reservoir"):
        records.update(run_reservoir(args, parameters))
    manifest = {"status": "complete", "mode": "saved_weights_inference",
                "training_data_loaded": False, "training_performed": False,
                "torch": torch.__version__, "numpy": np.__version__, "device": args.device,
                "device_policy": "Raw/stationary neural and HRC use requested device; quantile/affine-decoded S06 always use CPU as historically.",
                "execution_mode": args.execution_mode, "cuda_index": args.cuda_index,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "precision": {"allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                              "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                              "float32_matmul_precision": torch.get_float32_matmul_precision(),
                              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
                "max_sites": args.max_sites, "primitives": records,
                "preprocessing_sha256": digest(args.preprocessing), "quantiles_sha256": digest(args.quantiles)}
    (args.output / "dynamics_inference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
