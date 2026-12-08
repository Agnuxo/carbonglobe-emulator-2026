#!/usr/bin/env python3
"""Run the bounded IEEE transfer stages on the already reserved GPU."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path("/srv/ai-data-250-a/ieee-carbon")
WORK = ROOT / "research" / "transfer_20261113"
SCRIPT = WORK / "transfer_experiment_20261113.py"
EXPECTED_SHA256 = "230680807f1ec9a3ccd89c8739ac149284cb5c1b5eaa5b11707fcbd213fa2905"
PYTHON = ROOT / ".venv" / "bin" / "python"
GPU = "GPU-d60d12af-82b8-9913-7a5e-1177e774dafa"
ACTIVE_CHILD = None
STOPPING = False


def record(stage: str, **fields: object) -> None:
    """Atomically record the latest stage without overwriting experiment evidence."""
    payload = {"updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "stage": stage, **fields}
    path = WORK / "pipeline_state.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps(payload), flush=True)


def stop(signum: int, frame: object) -> None:
    """Forward a stop request to the active child and prevent a subsequent stage."""
    global STOPPING
    STOPPING = True
    if ACTIVE_CHILD is not None and ACTIVE_CHILD.poll() is None:
        ACTIVE_CHILD.send_signal(signum)


def run_stage(name: str, arguments: list[str], seconds: int) -> int:
    """Capture one stage's output and enforce a bounded runtime."""
    global ACTIVE_CHILD
    if STOPPING:
        raise InterruptedError("Stop requested before the next stage")
    log_path = WORK / (name + ".log")
    record(name, status="running", log=str(log_path))
    with log_path.open("a", encoding="utf-8") as log:
        ACTIVE_CHILD = subprocess.Popen([str(PYTHON), "-B", str(SCRIPT), *arguments],
                                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        try:
            return_code = ACTIVE_CHILD.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            ACTIVE_CHILD.terminate()
            try:
                ACTIVE_CHILD.wait(timeout=75)
            except subprocess.TimeoutExpired:
                ACTIVE_CHILD.kill()
                ACTIVE_CHILD.wait()
            return_code = 124
        finally:
            ACTIVE_CHILD = None
    record(name, status="finished" if return_code == 0 else "failed", return_code=return_code, log=str(log_path))
    return return_code


def main() -> int:
    """Validate ownership and immutable inputs, then run the independent stages."""
    if hashlib.sha256(SCRIPT.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError("The frozen experiment code changed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise RuntimeError("The reserved GPU UUID is required")
    old = subprocess.run(["systemctl", "show", "ieee-carbon-gpu1.service", "-p", "ActiveState", "--value"],
                         text=True, capture_output=True, check=True).stdout.strip()
    if old != "inactive":
        raise RuntimeError("The historical IEEE service has not drained successfully")
    if not (WORK / "run" / "preregistered_plan.json").is_file():
        raise RuntimeError("Preparation receipt is missing")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    shared = ["--root", str(ROOT), "--output", str(WORK / "run")]
    legacy_code = run_stage("legacy_gpu", ["legacy-benchmark", *shared, "--device", "cuda:0", "--checkpoints",
        str(ROOT / "models" / "CUP_0000_w256_d2_s0.pt"),
        str(ROOT / "models" / "CUP_0222_w768_d3_s20261118.pt")], 600)
    if STOPPING:
        return 130
    training_code = run_stage("transfer_training", ["run", *shared], 7290)
    record("complete", status="finished" if training_code == 0 else "failed",
           legacy_return_code=legacy_code, transfer_return_code=training_code,
           official_submission="No submissions are made by this runner")
    return training_code


if __name__ == "__main__":
    sys.exit(main())
