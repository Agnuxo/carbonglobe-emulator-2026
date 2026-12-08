"""Validate and stage the two predeclared transfer ensembles for official evaluation."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

folder = Path(__file__).resolve().parent / "submissions"
summary = json.loads((folder / "ensemble_summary.json").read_text(encoding="utf-8"))
ages = [1,10,20,30,50,70,100,150,200,250,300,350,400,450,500]
expected_ids = [f"{scenario}_{site}_{age}" for scenario in ["ssp126","ssp585"] for site in range(6171) for age in ages]
records = []
for arm in ["curve2", "full"]:
    metadata = summary["ensembles"][arm]["test_candidates"]["community_affine"]
    source = folder / f"ensemble_{arm}_community_affine.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == metadata["sha256"]
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["id", "height", "agb"]
        rows = list(reader)
    assert [row["id"] for row in rows] == expected_ids
    assert all(math.isfinite(float(row[target])) and float(row[target]) >= 0
               for row in rows for target in ["height","agb"])
    destination = folder / f"T1113_{arm}_2seed_affine.csv"
    if destination.exists():
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest
    else:
        shutil.copyfile(source, destination)
    records.append({"arm": arm, "file": str(destination), "sha256": digest, "rows": len(rows),
                    "validation": "PASS", "audit_metric": summary["ensembles"][arm]["audit_metric"],
                    "selection": "Predeclared equal two-seed ensemble; no fitting to audit or public scores"})
result = {"candidates": records, "paired_bootstrap": summary["paired_block_bootstrap"]}
(folder.parent / "ensemble_staging_receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
