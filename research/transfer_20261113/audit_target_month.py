"""Verify the cached December endpoint against every original CarbonGlobe site."""
import hashlib
import json
from pathlib import Path
import numpy as np

RAW = Path("E:/carbonglobe")
CACHE = Path("E:/ai-emulation-work")
OUT = Path("D:/PROJECTS/carbonglobe-emulator-2026/research/transfer_20261113/target_month_audit.json")
AGES = [1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def main():
    cached = np.load(CACHE / "train_ydec.npy", mmap_mode="r")
    y0 = np.load(CACHE / "train_y0.npy", mmap_mode="r")
    y40 = np.load(CACHE / "train_y40.npy", mmap_mode="r")
    findings = []
    for index, age in enumerate(AGES):
        path = RAW / f"glob_Y{age:03d}.npy"
        original = np.load(path, mmap_mode="r")
        if original.shape != (54152,41,12,7):
            raise ValueError(f"Unexpected original shape: {path.name}: {original.shape}")
        december = np.asarray(original[:,40,11,:2], dtype=np.float64)
        january = np.asarray(original[:,40,0,:2], dtype=np.float64)
        zero = np.asarray(original[:,0,11,:2], dtype=np.float64)
        cache_end = np.asarray(cached[:,index,40,:2], dtype=np.float64)
        cache_zero = np.asarray(cached[:,index,0,:2], dtype=np.float64)
        assert np.isfinite(december).all() and np.isfinite(zero).all()
        errors = {
            "cached_december40_max_abs": float(np.max(np.abs(december-cache_end))),
            "cached_december0_max_abs": float(np.max(np.abs(zero-cache_zero))),
            "cached_y40_max_abs": float(np.max(np.abs(december-np.asarray(y40[:,index,:2])))),
            "cached_y0_max_abs": float(np.max(np.abs(zero-np.asarray(y0[:,index,:2])))),
            "january_vs_december40_max_abs": float(np.max(np.abs(december-january))),
        }
        findings.append({"age":age,"raw_file":str(path),"raw_size":path.stat().st_size,**errors})
        print(json.dumps(findings[-1]), flush=True)
        if any(errors[name] > 1e-6 for name in errors if name.startswith("cached_")):
            raise ValueError(f"December cache mismatch at age {age}")
    receipt = {
        "status":"PASS","authority":"Original glob_Y age files, year40, December index11, height/agb channels0/1",
        "comparison":"All 54152 sites and all 15 ages, not a sample",
        "tolerance_atol":1e-6,"cached_shape":list(cached.shape),"ages":findings,
        "cache_sha256":{name:sha256(CACHE/name) for name in ["train_ydec.npy","train_y0.npy","train_y40.npy"]},
    }
    OUT.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps({"status":receipt["status"],"output":str(OUT),"cache_sha256":receipt["cache_sha256"]}), flush=True)

if __name__ == "__main__":
    main()
