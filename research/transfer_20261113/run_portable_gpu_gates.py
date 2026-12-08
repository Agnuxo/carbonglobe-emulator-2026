#!/usr/bin/env python3
"""Run real-checkpoint GPU parity gates for the portable inference entrypoint."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path("/srv/ai-data-250-a/ieee-carbon")
STUDY = ROOT / "research/transfer_20261113"
ENTRYPOINT = ROOT / "src/predict_submission.py"
MODULE = ROOT / "src/carbon_inference.py"
UUID = "GPU-d60d12af-82b8-9913-7a5e-1177e774dafa"
CHECKS = (
    ("curve2", "transfer", STUDY / "run", "curve2",
     "bd6d4c7dc484dc788e00fef7f6e6b4d61f4e64eb468858e88662436e65b7d920"),
    ("full", "transfer", STUDY / "run", "full",
     "bf2e905a854d74e84dce2653724f33313601c3b27cc6b36608149be333e9023b"),
    ("aux", "aux_shape", ROOT / "research/curve2_aux_shape_20261113_v1/run", "curve2_aux_shape",
     "cc6dd97ce966f23e6a40dfd029c1644b60b12b8f0e3fe0c409ac8ca0c356ec69"),
)


def sha256(path: Path) -> str:
    """Fingerprint the exact code or prediction bytes under test."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Run three sequential bounded inference gates without fitting or uploading."""
    expected_sources = {
        ENTRYPOINT: "595a3382548b770019842249028c7254e642af83cc6c4dfe3934ba64aff5ead9",
        MODULE: "8d03ba50841828ca27e20661b9a02aa6aaeb034409defd6db3245a03f4b6fe5f",
    }
    for path, expected in expected_sources.items():
        if sha256(path) != expected:
            raise RuntimeError(f"Frozen source mismatch: {path}")
    for unit in ("ieee-carbon-restore-20261113.service",
                 "ieee-carbon-transfer-20261113.service",
                 "ieee-carbon-aux-shape-20261113.service"):
        status = subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True)
        if status.stdout.strip() in ("active", "activating", "deactivating"):
            raise RuntimeError(f"Wait for the current GPU owner: {unit}")
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=UUID, OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", TZ="UTC")
    results = []
    for label, family, directory, prefix, expected in CHECKS:
        output = STUDY / f"portable_gpu_{label}_affine.csv"
        if output.exists():
            raise FileExistsError(f"Existing result is preserved: {output}")
        checkpoints = [directory / f"{prefix}_seed{seed}/checkpoint.pt"
                       for seed in (20261113, 20261114)]
        command = [sys.executable, "-u", str(ENTRYPOINT), "--root", str(ROOT),
                   "--family", family, "--checkpoints", *map(str, checkpoints),
                   "--transform", "community_affine", "--mode", "mission",
                   "--device", "cuda:0", "--max-runtime-seconds", "600",
                   "--output-file", str(output), "--expected-sha256", expected]
        print(json.dumps({"starting": label, "utc": datetime.now(timezone.utc).isoformat()}), flush=True)
        with (STUDY / f"portable_gpu_{label}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, env=environment, stdout=log,
                                     stderr=subprocess.STDOUT, timeout=630)
        actual = sha256(output) if output.is_file() else None
        result = {"label": label, "returncode": process.returncode,
                  "expected_sha256": expected, "actual_sha256": actual,
                  "passed": process.returncode == 0 and actual == expected,
                  "output": str(output), "command": command}
        results.append(result)
        (STUDY / "portable_gpu_gates.json").write_text(
            json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                        "training_performed": False, "results": results,
                        "complete": len(results) == len(CHECKS),
                        "all_passed": len(results) == len(CHECKS) and all(r["passed"] for r in results)},
                       indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
        if not result["passed"]:
            raise RuntimeError(f"Portable inference gate failed: {label}")
    print("All three real-checkpoint portable inference gates passed.", flush=True)


if __name__ == "__main__":
    main()
