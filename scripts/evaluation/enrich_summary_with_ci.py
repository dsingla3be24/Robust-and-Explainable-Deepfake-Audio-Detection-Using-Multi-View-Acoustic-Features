import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
summary_path = os.path.join(BASE_DIR, "results/corrected_evaluation_summary.json")
audit_path = os.path.join(BASE_DIR, "results/audit_statistical_verification.json")

with open(summary_path, "r") as f:
    summary = json.load(f)
with open(audit_path, "r") as f:
    audit = json.load(f)

summary["heldout_statistical_confidence_intervals_95"] = audit

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)

print("Successfully enriched results/corrected_evaluation_summary.json with 95% confidence intervals!")
