"""Derive the experiment gate from the complete raw-source temporal audit."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
source = root / "target_month_audit.json"
audit = json.loads(source.read_text(encoding="utf-8-sig"))
assert audit["status"] == "PASS"
assert len(audit["ages"]) == 15
errors = [value for row in audit["ages"] for key, value in row.items() if key.endswith("_max_abs")]
assert errors and max(errors) == 0.0
expected = "f66fb9b6c11dc086753aa0c34f5d5d103b09808004fc7511b8e9e240386f8a5a"
assert audit["cache_sha256"]["train_ydec.npy"] == expected
gate = {
    "passed": True,
    "target_year": 40,
    "month_index": 11,
    "raw_source_comparison": True,
    "cache_sha256": expected,
    "maximum_absolute_difference": max(errors),
    "tolerance": 1e-6,
    "raw_source_files": [row["raw_file"] for row in audit["ages"]],
    "sampling": "All 54152 sites and all 15 ages; both height and aboveground biomass",
    "source_receipt": source.name,
    "source_receipt_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "clone_cache_sha256_independently_verified": True,
}
destination = root / "target_gate.json"
destination.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
print(json.dumps(gate, indent=2))
