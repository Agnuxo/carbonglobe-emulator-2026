"""Read only the competition's latest submission status and quota."""
import json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
competition = "ieee-bigdata-cup-2026-ai-emulation-challenge"
submissions = api.competition_submissions(competition)
selected = []
for submission in submissions:
    name = str(getattr(submission, "file_name", getattr(submission, "fileName", "")))
    if name.startswith("T1113_") or name == "S1109.csv":
        selected.append({key: str(getattr(submission, key, "")) for key in
                         ["ref", "file_name", "date", "description", "status", "public_score"]})
quota = api.competition_get_submission_limits(competition)
result = {"submissions": selected, "quota": {key: getattr(quota, key) for key in
          ["num_today", "num_total", "num_allowed_now", "limited_by_total"]}}
destination = Path(__file__).with_name("official_submission_status.json")
destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
