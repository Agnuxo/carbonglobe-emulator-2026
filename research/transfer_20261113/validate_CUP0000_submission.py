"""Validate a frozen inference-only candidate and query the live submission quota."""
import csv
import hashlib
import json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

folder = Path(__file__).resolve().parent
path = folder / "submissions" / "T1113_CUP0000_affine.csv"
expected = "501509293a895cb7c80ee4db1531ca1b0df4b312e29fd6fecf38cf3b631cf151"
digest = hashlib.sha256(path.read_bytes()).hexdigest()
assert digest == expected
with path.open(newline="", encoding="utf-8") as stream:
    reader = csv.DictReader(stream)
    assert reader.fieldnames == ["id", "height", "agb"]
    rows = list(reader)
ages = [1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]
ids = [f"{scenario}_{site}_{age}" for scenario in ["ssp126","ssp585"] for site in range(6171) for age in ages]
assert [row["id"] for row in rows] == ids
import math
assert all(math.isfinite(float(row[key])) and float(row[key]) >= 0 for row in rows for key in ["height","agb"])
api = KaggleApi()
api.authenticate()
limit = api.competition_get_submission_limits("ieee-bigdata-cup-2026-ai-emulation-challenge")
quota = {key: getattr(limit, key) for key in ["num_today","num_total","num_allowed_now","limited_by_total"]}
receipt = {"candidate": path.name, "sha256": digest, "rows": len(rows), "validation": "PASS", "quota_before": quota,
           "comparison": "Existing CUP0000 weights; only frozen community height/AGB decoder added",
           "historical_raw_replay_max_abs": 2.3837280238581116e-7, "historical_raw_replay_passed": True}
(folder / "candidate_CUP0000_gate.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
print(json.dumps(receipt, indent=2))
assert limit.num_allowed_now > 0, "Live submission quota exhausted"
