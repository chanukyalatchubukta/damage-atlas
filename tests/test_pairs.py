import io
import unittest
from test_workflow import app, ROOT


class ImagePairs(unittest.TestCase):
    def test_sample_matches_exported_checkpoint(self):
        client = app.test_client()

        def upload(when):
            return io.BytesIO(
                (ROOT / f"static/sample-{when}.png").read_bytes()
            ), when + ".png"

        res = client.post(
            "/api/assessments",
            data={"before": upload("before"), "images": upload("after")},
        )
        self.assertEqual(res.status_code, 201)
        identifier = res.json["ids"][0]
        record = next(
            r for r in client.get("/api/assessments").json if r["id"] == identifier
        )
        self.assertTrue(record["paired"])
        control = client.post("/api/assessments", data={"images": upload("after")})
        other = next(
            r
            for r in client.get("/api/assessments").json
            if r["id"] == control.json["ids"][0]
        )
        self.assertEqual(
            record["model"], client.get("/api/health").json["model"] + "-crop"
        )
        self.assertEqual(record["scores"], other["scores"])
        self.assertEqual(
            client.get(f"/api/assessments/{identifier}/before").mimetype, "image/jpeg"
        )
        self.assertEqual(
            client.get(f"/api/assessments/{identifier}/image").mimetype, "image/jpeg"
        )
        invalid = client.post(
            "/api/assessments",
            data={
                "images": [upload("after"), upload("after")],
                "before": upload("before"),
            },
        )
        self.assertEqual(invalid.status_code, 400)
