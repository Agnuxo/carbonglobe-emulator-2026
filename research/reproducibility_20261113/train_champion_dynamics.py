"""Train the frozen neural and reservoir recipes on the organizer's hardware.

Numerical fitting, checkpoint serialization, and prediction are delegated without
changes to restore_champion_dynamics.py. This portable entry point configures
paths and a user-selected CPU/CUDA device; it has no workspace UUID or lock.
Use the separate mission runner for the shared research GPU.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
import restore_champion_dynamics as core

REQUIRED_INPUTS = (
    "train_y0.npy", "train_ydec.npy", "train_xann.npy", "data_stats.npz",
    "ssp126_test_y0.npy", "ssp585_test_y0.npy",
    "test_xann_ssp126.npy", "test_xann_ssp585.npy",
)

def prepare_workspace(args):
    """Expose inputs privately without changing the source dataset."""
    work = args.output / "input_links"
    work.mkdir(parents=True)
    methods = {}
    for name in REQUIRED_INPUTS:
        source, destination = (args.data / name).resolve(), work / name
        if not source.is_file():
            raise FileNotFoundError(source)
        if args.copy_inputs:
            shutil.copy2(source, destination)
            methods[name] = "copy"
            continue
        try:
            destination.symlink_to(source)
            methods[name] = "symlink"
        except OSError:
            try:
                os.link(source, destination)
                methods[name] = "hardlink_read_only"
            except OSError:
                shutil.copy2(source, destination)
                methods[name] = "copy"
    core.write_json(work / "bad_channels.json", core.BAD)
    for variable in ("WORK_DIR", "CG_DIR", "COMP_DIR"):
        os.environ[variable] = str(work)
    os.environ["HRC_SRC"] = str(args.reservoir_source)
    sys.path.insert(0, str(args.legacy_source))
    sys.path.insert(0, str(args.reservoir_source))
    return work, methods

def load_frozen_module(name, source):
    """Import a legacy module from its explicit file, independent of cwd/src."""
    path = source / f"{name}.py"
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"Cannot load the frozen numerical module: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    if Path(module.__file__).resolve() != path.resolve():
        raise ImportError(f"The imported module does not match the frozen source: {name}")
    return module

def runtime_precision(torch):
    """Record the numerical flags that affect the historical CUDA recipe."""
    return {
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }

def main():
    """Parse a portable training plan and optionally execute its frozen recipe."""
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New empty output directory.")
    parser.add_argument("--legacy-source", type=Path, default=source / "training_source")
    parser.add_argument("--reservoir-source", type=Path, default=source / "reservoir_source")
    parser.add_argument("--references", type=Path, help="Optional archived arrays used only after fitting.")
    parser.add_argument("--components", choices=("all", "neural", "reservoir"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cuda-index", type=int, default=0, help="Index within CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--copy-inputs", action="store_true", help="Copy instead of linking large training inputs.")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.cuda_index < 0 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Threads must be positive, CUDA index nonnegative, and seeds unique.")
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    args.legacy_source = args.legacy_source.resolve()
    args.reservoir_source = args.reservoir_source.resolve()
    if not args.execute:
        print(json.dumps({
            "status": "plan_only", "device": args.device, "cuda_index": args.cuda_index,
            "threads": args.threads, "components": args.components, "seeds": args.seeds,
            "data": str(args.data), "output": str(args.output),
            "legacy_source": str(args.legacy_source),
            "reservoir_source": str(args.reservoir_source),
            "workspace_uuid_required": False, "workspace_lock_required": False,
            "numerical_implementation": str(Path(core.__file__).resolve()),
            "note": "CPU training is supported but can be much slower than CUDA.",
        }, indent=2))
        return
    if args.output == args.data or args.data in args.output.parents:
        raise ValueError("The output must be outside the source dataset.")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new empty output directory.")
    for name in REQUIRED_INPUTS:
        if not (args.data / name).is_file():
            raise FileNotFoundError(args.data / name)
    for path in (args.legacy_source / "common.py",
                 args.legacy_source / "dataset.py",
                 args.legacy_source / "nn_onestep.py",
                 args.legacy_source / "hrc_onestep.py",
                 args.reservoir_source / "holographic_reservoir" / "model.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(args.threads)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        if not torch.cuda.is_available() or args.cuda_index >= torch.cuda.device_count():
            raise RuntimeError("The requested visible CUDA device is unavailable.")
        torch.cuda.set_device(args.cuda_index)
        device = f"cuda:{args.cuda_index}"
    else:
        device = "cpu"
    # These are the observed historical numerical flags, not stricter new settings.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True, exist_ok=True)
    references_requested = args.references is not None
    args.references = (args.references.resolve() if references_requested
                       else args.output / "comparison_references_not_supplied")
    work, input_methods = prepare_workspace(args)
    core.np, core.torch = np, torch
    load_frozen_module("common", args.legacy_source)
    load_frozen_module("dataset", args.legacy_source)
    hrc = load_frozen_module("hrc_onestep", args.legacy_source)
    hrc.DEV = device
    neural = load_frozen_module("nn_onestep", args.legacy_source)
    neural.DEV = device
    environment = {
        "execution_mode": "portable", "torch": torch.__version__,
        "cuda_build": torch.version.cuda, "numpy": np.__version__, "device": device,
        "threads": args.threads, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(args.cuda_index) if args.device == "cuda" else None,
        "precision": runtime_precision(torch), "chunks": {"neural": 96, "reservoir": 120},
        "comparison_references_supplied": references_requested,
        "input_methods": input_methods,
        "runner_sha256": core.digest(core.__file__),
        "portable_entrypoint_sha256": core.digest(__file__),
        "sources_sha256": {str(p.relative_to(args.legacy_source)): core.digest(p)
                           for p in sorted(args.legacy_source.glob("*.py"))},
        "reservoir_package_sha256": {str(p.relative_to(args.reservoir_source)): core.digest(p)
                                     for p in sorted(args.reservoir_source.rglob("*.py"))},
        "input_data_sha256": {name: core.digest(work / name) for name in REQUIRED_INPUTS},
        "note": "Same recipe does not guarantee historical identity across runtimes or hardware.",
    }
    core.write_json(args.output / "recovery_environment.json", environment)
    ym, ys = core.save_preprocessing(work, args.output)
    result = {"environment": environment}
    if args.components in ("all", "neural"):
        result["neural"] = core.recover_neural(args, work, ym, ys)
    if args.components in ("all", "reservoir"):
        result["reservoir"] = core.recover_reservoir(args, work, ym, ys)
    result["status"] = "complete"
    core.write_json(args.output / "dynamics_recovery_report.json", result)
    print("Portable training completed; read the numerical comparison before claiming identity.")

if __name__ == "__main__":
    main()
