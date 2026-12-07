import csv
import io
import json
import os
import tempfile
import unittest

storage = tempfile.TemporaryDirectory()
os.environ["ATLAS_DATA"] = storage.name
from app import app, ROOT, LABELS, scene_metrics
from engine import REVIEW_THRESHOLD


class Workflow(unittest.TestCase):
    def test_assess_review_and_export(self):
        client = app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(
            client.get("/api/health").json["model"], scene_metrics["model_id"]
        )

        def sample():
            return io.BytesIO((ROOT / "examples/major-damage.jpg").read_bytes())

        response = client.post(
            "/api/assessments",
            data={
                "incident": "Field trial",
                "images": [(sample(), "roof.jpg"), (sample(), "roof2.jpg")],
            },
        )
        self.assertEqual(response.status_code, 201)
        idx = response.json["ids"][0]
        r = next(r for r in client.get("/api/assessments").json if r["id"] == idx)
        self.assertAlmostEqual(sum(r["scores"]), 1, places=5)
        self.assertEqual(r["prediction"], LABELS[r["scores"].index(max(r["scores"]))])
        flagged = r["score"] < REVIEW_THRESHOLD or r["prediction"] in LABELS[2:]
        self.assertEqual(r["status"], "Needs review" if flagged else "Assessed")
        self.assertEqual(
            client.get(f"/api/assessments/{idx}/image").mimetype, "image/jpeg"
        )
        path = f"/api/assessments/{idx}/reviews"
        for label in LABELS[1:3]:
            self.assertEqual(
                client.post(
                    path, json={"label": label, "note": "Manual inspection"}
                ).status_code,
                200,
            )
        self.assertEqual(
            [x["label"] for x in client.get(path).json],
            ["major-damage", "minor-damage"],
        )
        report = list(
            csv.DictReader(
                io.StringIO(client.get("/api/export.csv").get_data(as_text=True))
            )
        )
        row = next(x for x in report if int(x["id"]) == idx)
        self.assertEqual(row["prediction"], r["prediction"])
        self.assertEqual(row["reviewed_label"], "major-damage")
        self.assertEqual(row["status"], "Reviewed")
        self.assertEqual(client.post(path, json={"label": "unknown"}).status_code, 400)
        before = len(client.get("/api/assessments").json)
        bad = client.post(
            "/api/assessments",
            data={
                "images": [(sample(), "ok.jpg"), (io.BytesIO(b"invalid"), "bad.jpg")]
            },
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(len(client.get("/api/assessments").json), before)

    def test_evaluation_matches_predictions(self):
        metrics = json.loads((ROOT / "models/evaluation.json").read_text())
        with (ROOT / "models/test_predictions.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len({r["building"] for r in rows}), len(rows))
        self.assertEqual(
            sum(r["reference"] == r["prediction"] for r in rows), metrics["correct"]
        )
        self.assertAlmostEqual(metrics["accuracy"], metrics["correct"] / len(rows))
        self.assertFalse(set(metrics["train_events"]) & set(metrics["test_events"]))
