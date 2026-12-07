import io
import json
import unittest
from test_workflow import app, ROOT


class MarkedScenes(unittest.TestCase):
    def test_marked_building_round_trip(self):
        client = app.test_client()
        report = json.loads((ROOT / "models/context_evaluation.json").read_text())
        sample = report["sample"]

        def upload(box, focus="standard"):
            data = (ROOT / "static/context-sample.png").read_bytes()
            result = client.post(
                "/api/assessments",
                data={
                    "images": (io.BytesIO(data), "scene.png"),
                    "hazard": sample["hazard"],
                    "building_box": json.dumps(box),
                    "scene_focus": focus,
                    "incident": "Scene validation",
                },
            )

            result.request.environ["wsgi.input"].close()
            return result

        response = upload(sample["box"])
        self.assertEqual(response.status_code, 201, response.data)
        identifier = response.json["ids"][0]
        record = next(
            r for r in client.get("/api/assessments").json if r["id"] == identifier
        )
        self.assertTrue(record["marked_scene"])
        self.assertEqual(record["model"], report["model_id"] + "-scene")
        self.assertEqual(record["prediction"], sample["prediction"])
        self.assertAlmostEqual(record["score"], sample["score"], places=3)
        self.assertEqual(
            client.get(f"/api/assessments/{identifier}/context").mimetype, "image/jpeg"
        )
        self.assertIn(
            "marked-scene", client.get("/api/export.csv").get_data(as_text=True)
        )
        self.assertEqual(upload([33, 20, 2, 50]).status_code, 400)
        self.assertEqual(upload([-1, 2, 100, 100]).status_code, 400)

    def test_blind_events_were_reserved(self):
        training = json.loads((ROOT / "models/context_training.json").read_text())
        evaluation = json.loads((ROOT / "models/context_evaluation.json").read_text())
        blind = set(evaluation["report"]["blind_by_event"])
        self.assertEqual(blind, {"tuscaloosa-tornado", "woolsey-fire", "sunda-tsunami"})
        for key in ("training_scenes", "validation_scenes"):
            self.assertFalse(blind & {s.split("_")[0] for s in training[key]})
        self.assertFalse(
            set(training["training_scenes"]) & set(training["validation_scenes"])
        )
