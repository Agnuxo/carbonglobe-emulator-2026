"""Assemble model-only release assets after the authorized restoration completes."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path

SCRIPTS = ["restore_champion_boosters.py","restore_champion_dynamics.py",
           "infer_champion_dynamics.py","compose_champion.py","prepare_official_data.py",
           "reproduce_champion.py","verify_champion.py","build_release_bundle.py",
           "train_champion_dynamics.py"]

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def copy_verified(source,destination,expected=None):
    source=Path(source)
    if expected is not None and digest(source)!=expected:
        raise ValueError(f"Source weight fingerprint mismatch: {source}")
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() and digest(destination)!=digest(source):
        raise FileExistsError(f"Refusing to overwrite a different model: {destination}")
    shutil.copy2(source,destination)
    if digest(source)!=digest(destination):
        raise RuntimeError(f"Copy verification failed: {destination}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root",type=Path,required=True)
    parser.add_argument("--release",type=Path,required=True)
    args=parser.parse_args()
    work=args.work_root
    source=work/"dynamics_bundle"
    report_path=source/"dynamics_recovery_report.json"
    if not report_path.is_file():
        raise RuntimeError("The GPU restoration has not produced its completion report.")
    report=json.loads(report_path.read_text())
    if report.get("status")!="complete":
        raise RuntimeError("The GPU restoration is incomplete.")
    neural=report.get("neural",[])
    if sorted(item["seed"] for item in neural)!=[2,3,4]:
        raise ValueError("Exactly restored seeds2,3,4 are required.")
    if any(not item["checkpoint_tensor_roundtrip_exact"] for item in neural):
        raise ValueError("A neural checkpoint failed its tensor roundtrip.")
    reservoir=report["reservoir"]
    if reservoir["samples"]!=54152*15*40 or not reservoir["checkpoint_tensor_roundtrip_exact"]:
        raise ValueError("The full-site HRC fit or checkpoint roundtrip is incomplete.")
    runtime=report["environment"]
    if digest(work/"restore_champion_dynamics.py")!=runtime["runner_sha256"]:
        raise ValueError("The active training runner changed since restoration started.")
    boosters=args.release/"models"/"boosters"
    booster_report=json.loads((boosters/"booster_recovery_report.json").read_text())
    if len(booster_report["models"])!=8:
        raise ValueError("Eight saved boosters are required.")
    for item in booster_report["models"]:
        path=boosters/Path(item["model_path"]).name
        if digest(path)!=item["sha256"]:
            raise ValueError(f"Booster fingerprint mismatch: {path}")
    destination=args.release/"models"/"dynamics"
    for item in neural:
        copy_verified(source/"neural"/item["model"],destination/"neural"/item["model"],item["sha256"])
        for suffix in ("training","recovery"):
            name=f"ens_s{item['seed']}_{suffix}.json"
            copy_verified(source/"neural"/name,destination/"neural"/name)
    copy_verified(source/"reservoir"/reservoir["model"],
                  destination/"reservoir"/reservoir["model"],reservoir["sha256"])
    copy_verified(source/"reservoir"/"reservoir_recovery.json",
                  destination/"reservoir"/"reservoir_recovery.json")
    for name in ("dynamics_preprocessing.npz","recovery_environment.json","dynamics_recovery_report.json"):
        copy_verified(source/name,destination/name)
    for name in SCRIPTS:
        shutil.copy2(work/name,args.release/name)
    for name in ("README.md", "requirements.txt"):
        if (work/name).exists():
            shutil.copy2(work/name,args.release/name)
    shutil.copytree(work/"legacy_source",args.release/"training_source",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    shutil.copytree(work/"reservoir_source",args.release/"reservoir_source",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for path in (args.release/"models").rglob("*.npy"):
        if path.name!="C01_affine_coefficients.npy":
            raise ValueError(f"A prediction array must not be packaged as a model: {path}")
    inventory={}
    for path in sorted(args.release.rglob("*")):
        if path.is_file() and path != args.release/"release_manifest.json" and "__pycache__" not in path.parts:
            inventory[str(path.relative_to(args.release))]={"bytes":path.stat().st_size,"sha256":digest(path)}
    manifest={"status":"weights_complete","final_prediction_verification":"Pending separate reproduction and final CSV comparison.",
              "neural_models":4,"boosters":8,"reservoirs":1,"files":inventory,
              "historical_prediction_arrays_packaged":False,
              "training_runner_sha256":runtime["runner_sha256"]}
    (args.release/"release_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({key:manifest[key] for key in ("status","neural_models","boosters","reservoirs","historical_prediction_arrays_packaged")},indent=2))

if __name__=="__main__":
    main()
