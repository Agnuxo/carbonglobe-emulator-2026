"""Regenerate the frozen champion recipe from official test inputs and model weights.

This entry point performs preprocessing-independent inference only. It never
trains, downloads, accesses Kaggle or reads an archived prediction file.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def verify_release_inventory(bundle, required_paths):
    """Verify every frozen release asset before starting any numerical process."""
    bundle = Path(bundle).resolve()
    manifest_path = bundle / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inventory = manifest.get("files")
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError("The release manifest must contain a nonempty file inventory.")
    for name, expected in inventory.items():
        if not isinstance(name, str) or chr(92) in name or ":" in name:
            raise ValueError(f"Unsafe inventory path: {name!r}")
        relative = PurePosixPath(name)
        if relative.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
            raise ValueError(f"Unsafe inventory path: {name!r}")
        if name == "release_manifest.json":
            raise ValueError("The release manifest cannot contain its own hash.")
        path = bundle.joinpath(*relative.parts)
        resolved = path.resolve()
        if bundle not in resolved.parents or not resolved.is_file():
            raise ValueError(f"Missing or escaping inventory asset: {name}")
        if not isinstance(expected, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(expected.get("sha256", ""))):
            raise ValueError(f"Invalid fingerprint metadata: {name}")
        if path.stat().st_size != expected.get("bytes") or digest(path) != expected["sha256"]:
            raise ValueError(f"Release asset fingerprint mismatch: {name}")
    actual = {path.relative_to(bundle).as_posix() for path in bundle.rglob("*")
              if path.is_file() and path != manifest_path
              and "__pycache__" not in path.parts and path.suffix != ".pyc"}
    if actual != set(inventory):
        raise ValueError(f"Release inventory differs from its files: {sorted(actual.symmetric_difference(inventory))}")
    for path in required_paths:
        relative = Path(path).resolve().relative_to(bundle).as_posix()
        if relative not in inventory:
            raise ValueError(f"A required input is absent from the frozen inventory: {relative}")
    return {"status": "PASS", "verified_files": len(inventory),
            "manifest_sha256": digest(manifest_path)}

def execute(command, records):
    started=time.monotonic()
    print("Running",Path(command[1]).name,flush=True)
    subprocess.run(command,check=True)
    records.append({"command":command,"seconds":time.monotonic()-started,"returncode":0})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Prepared official test inputs; prepare_official_data.py creates these.")
    parser.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parent,help="Release directory containing models and frozen configuration.")
    parser.add_argument("--output",type=Path,required=True,help="New empty output directory.")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--execution-mode",choices=("portable","mission"),default="portable")
    parser.add_argument("--cuda-index",type=int,default=0)
    parser.add_argument("--emit-components",action="store_true")
    args=parser.parse_args()
    source=args.bundle.resolve()
    if source in args.output.resolve().parents:
        raise ValueError("Inference output must be outside the frozen release directory.")
    boosters=args.bundle/"models"/"boosters"
    dynamics=args.bundle/"models"/"dynamics"
    seed1=args.bundle/"models"/"S06_nn_clamp.pt"
    specification=args.bundle/"configuration"/"S1109_composition_manifest.json"
    dependencies=args.bundle/"dependencies"
    required=[seed1,specification,boosters/"booster_recovery_report.json",
              boosters/"quantile_map.npz",boosters/"C01_affine_coefficients.npy",
              boosters/"dynamics_preprocessing.npz",dynamics/"reservoir"/"S03_hrc_n400.npz"]
    required.extend(boosters/f"{name}_{target}.txt" for name in ("H2","H3","L3_aff","L3_nc") for target in ("height","agb"))
    required.extend(dynamics/"neural"/f"ens_s{seed}.pt" for seed in (2,3,4))
    required.extend(source/name for name in ("restore_champion_boosters.py",
                    "infer_champion_dynamics.py","compose_champion.py","reproduce_champion.py"))
    required_bundle=list(required)
    required.extend(args.data/name for name in ("sample_submission.csv","ssp126_test_y0.npy",
                    "ssp585_test_y0.npy","test_xann_ssp126.npy","test_xann_ssp585.npy"))
    missing=[str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("The inference bundle is incomplete:\n"+"\n".join(missing))
    inventory_verification=verify_release_inventory(args.bundle, required_bundle)
    if digest(__file__) != digest(source/"reproduce_champion.py"):
        raise ValueError("The executing entry point does not match the frozen release entry point.")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new empty output directory to preserve earlier results.")
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["OMP_NUM_THREADS"]="2"
    os.environ["OPENBLAS_NUM_THREADS"]="2"
    os.environ["MKL_NUM_THREADS"]="2"
    records=[]
    command=[sys.executable,str(source/"restore_champion_boosters.py")]
    if dependencies.is_dir() and sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64"):
        command.extend(["--deps",str(dependencies)])
    command.extend(["infer","--data",str(args.data),"--model-root",str(boosters),
                    "--output",str(args.output/"booster_predictions")])
    execute(command,records)
    execute([sys.executable,str(source/"infer_champion_dynamics.py"),
             "--data",str(args.data),"--preprocessing",str(boosters/"dynamics_preprocessing.npz"),
             "--quantiles",str(boosters/"quantile_map.npz"),"--seed1",str(seed1),
             "--dynamics-root",str(dynamics),"--output",str(args.output/"dynamics_predictions"),
             "--device",args.device,"--execution-mode",args.execution_mode,
             "--cuda-index",str(args.cuda_index)],records)
    command=[sys.executable,str(source/"compose_champion.py"),
             "--data",str(args.data),"--model-root",str(boosters),
             "--booster-predictions",str(args.output/"booster_predictions"),
             "--dynamics-predictions",str(args.output/"dynamics_predictions"),
             "--composition",str(specification),"--output",str(args.output/"final")]
    if args.emit_components:
        command.append("--emit-components")
    execute(command,records)
    destination=args.output/"final"/"S1109_restored_candidate.csv"
    report={"status":"complete","mode":"official_test_inputs_and_saved_weights_only",
            "device":args.device,"execution_mode":args.execution_mode,
            "dynamics_device_policy":"Raw/stationary neural and HRC use requested device; mapped/affine S06 use CPU.",
            "training_performed":False,"historical_predictions_loaded":False,
            "release_inventory_verification":inventory_verification,
            "output":str(destination),"output_sha256":digest(destination),"steps":records}
    (args.output/"reproduction_receipt.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
