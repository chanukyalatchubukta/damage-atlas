import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import REVIEW_THRESHOLD


def update(directory):
    path = directory / "evaluation.json"
    report = json.loads(path.read_text())
    with (directory / "test_predictions.csv").open() as file:
        rows = list(csv.DictReader(file))
    severe = {"major-damage", "destroyed"}
    queued = [
        r
        for r in rows
        if float(r["score"]) < REVIEW_THRESHOLD or r["prediction"] in severe
    ]
    report["review_policy"] = {
        "threshold": REVIEW_THRESHOLD,
        "queued": len(queued),
        "total": len(rows),
        "severe_queued": sum(r["reference"] in severe for r in queued),
        "severe_total": sum(r["reference"] in severe for r in rows),
    }
    path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    update(Path(sys.argv[1]))
