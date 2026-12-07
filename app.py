import csv
import io
import json
import math
import os
import warnings
from datetime import datetime, timezone
from flask import Flask, abort, jsonify, render_template, request, Response, send_file
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from storage import Database
from resnet_engine import ResidualPredictor
from context_engine import (
    CONTEXT_HAZARDS,
    ScenePredictor,
    views,
    tight_view,
    legacy_scores,
)
from engine import DISPLAY, LABELS, REVIEW_THRESHOLD, ROOT

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
database = Database()
model = ResidualPredictor(ROOT / "models")
hazard_config = json.loads((ROOT / "models/hazard_priors.json").read_text())
scene_metrics = json.loads((ROOT / "models/context_evaluation.json").read_text())
scene_model = ScenePredictor(ROOT / "models")


def blend_score(patches, hazards, mode):
    w = scene_metrics["weights"][mode]
    base = legacy_scores(model, hazard_config, patches, hazards)
    return w * scene_model.predict(patches, hazards) + (1 - w) * base if w else base


def jpeg(im):
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(row):
    result = dict(row)
    result["scores"] = json.loads(result["scores"])
    return result


COLUMNS = "id,filename,incident,hazard,created,prediction,score,scores,model,status,reviewed_label,note,EXISTS(SELECT 1 FROM image_pairs WHERE assessment=assessments.id) AS paired,EXISTS(SELECT 1 FROM scene_regions WHERE assessment=assessments.id) AS marked_scene"


@app.get("/")
def home():
    return render_template(
        "index.html",
        labels=LABELS,
        display=DISPLAY,
        hazards=CONTEXT_HAZARDS,
        scene_hazards=CONTEXT_HAZARDS,
    )


@app.get("/api/health")
def health():
    return jsonify(status="ready", model=scene_metrics["model_id"])


@app.get("/api/samples/scene")
def sample_scene():
    return jsonify(
        {k: scene_metrics["sample"][k] for k in ("scene", "event", "box", "hazard")}
    )


@app.get("/api/assessments/<int:identifier>/context")
def marked_preview(identifier):
    with database.session() as conn:
        row = database.execute(
            conn, "SELECT preview FROM scene_regions WHERE assessment=?", (identifier,)
        ).fetchone()
    if not row:
        abort(404)
    return send_file(io.BytesIO(row["preview"]), mimetype="image/jpeg")


@app.get("/api/assessments/<int:identifier>/before")
def before_preview(identifier):
    with database.session() as conn:
        row = database.execute(
            conn, "SELECT preview FROM image_pairs WHERE assessment=?", (identifier,)
        ).fetchone()
    if not row:
        abort(404)
    return send_file(io.BytesIO(row["preview"]), mimetype="image/jpeg")


@app.get("/api/assessments")
def history():
    with database.session() as conn:
        return jsonify(
            [
                record(r)
                for r in database.execute(
                    conn, f"SELECT {COLUMNS} FROM assessments ORDER BY id DESC"
                )
            ]
        )


@app.get("/api/assessments/<int:identifier>/image")
def preview(identifier):
    with database.session() as conn:
        row = database.execute(
            conn, "SELECT preview FROM assessments WHERE id=?", (identifier,)
        ).fetchone()
    if not row:
        abort(404)
    return send_file(io.BytesIO(row["preview"]), mimetype="image/jpeg")


@app.post("/api/assessments")
def assess():
    hazard = request.form.get("hazard", "Unknown")
    raw_box = request.form.get("building_box")
    box = None
    if raw_box is not None:
        try:
            box = json.loads(raw_box)
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
            ):
                raise ValueError()
        except (ValueError, OverflowError, TypeError):
            return jsonify(error="Mark one valid building rectangle."), 400
    if hazard not in CONTEXT_HAZARDS:
        return jsonify(error="Choose a listed hazard type."), 400
    files = request.files.getlist("images")
    incident = request.form.get("incident", "").strip() or "Unassigned"
    if len(incident) > 100 or not 1 <= len(files) <= 16:
        return jsonify(
            error="Choose 1–16 images and an incident name of up to 100 characters."
        ), 400
    before_files = request.files.getlist("before")
    if before_files and (len(before_files) != 1 or len(files) != 1):
        return jsonify(
            error="Upload one before image and one after image for a paired assessment."
        ), 400
    if box is not None and (before_files or len(files) != 1):
        return jsonify(
            error="Supply one post-disaster scene with the marked building."
        ), 400
    images, previews = [], []
    for upload in files + before_files:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(upload.stream) as src:
                    if (
                        src.format not in {"JPEG", "PNG", "WEBP"}
                        or src.width * src.height > 16000000
                        or min(src.size) < 7
                    ):
                        raise ValueError()
                    im = ImageOps.exif_transpose(src).convert("RGB")
                    if box is None:
                        im.thumbnail((768, 768))
                    images.append(im)
                    previews.append(jpeg(im) if box is None else None)
        except (
            OSError,
            ValueError,
            Image.DecompressionBombWarning,
            Image.DecompressionBombError,
            UnidentifiedImageError,
        ):
            return jsonify(
                error="Each file must be a readable JPG, PNG or WebP, at least 7 pixels per side and under 16 megapixels."
            ), 400
    if box is not None:
        src = images[0]
        x, y, X, Y = box
        if not (
            0 <= x < X <= src.width
            and 0 <= y < Y <= src.height
            and min(X - x, Y - y) >= 7
        ):
            return jsonify(
                error="Keep the box inside the image and at least seven pixels wide and tall."
            ), 400
        patch = views(src, box)
        scores = blend_score([patch], [hazard], "scene")
        marked = patch[0].copy()
        ImageDraw.Draw(marked).rectangle(patch[3], outline=(225, 255, 69), width=2)
        previews[0] = jpeg(patch[2])
        model_id = scene_metrics["model_id"] + "-scene"
    else:
        scores = blend_score(
            [tight_view(im) for im in images[: len(files)]],
            [hazard] * len(files),
            "tight",
        )
        model_id = scene_metrics["model_id"] + "-crop"
    ids = []
    with database.session() as conn:
        for upload, probabilities, thumb in zip(files, scores, previews):
            i = int(probabilities.argmax())
            score = float(probabilities[i])
            cur = database.execute(
                conn,
                """INSERT INTO assessments(filename,incident,hazard,created,prediction,score,scores,model,preview,status)
            VALUES(?,?,?,?,?,?,?,?,?,?) RETURNING id""",
                (
                    (upload.filename or "building")
                    .replace("\\", "/")
                    .split("/")[-1][:200],
                    incident,
                    hazard,
                    now(),
                    LABELS[i],
                    score,
                    json.dumps(probabilities.tolist()),
                    model_id,
                    thumb,
                    "Needs review"
                    if score < REVIEW_THRESHOLD or i >= 2
                    else "Assessed",
                ),
            )
            identifier = cur.fetchone()["id"]
            if before_files:
                database.execute(
                    conn,
                    "INSERT INTO image_pairs(assessment,preview) VALUES(?,?)",
                    (identifier, previews[1]),
                )
            if box is not None:
                database.execute(
                    conn,
                    "INSERT INTO scene_regions(assessment,preview,box) VALUES(?,?,?)",
                    (identifier, jpeg(marked), json.dumps(box)),
                )
            ids.append(identifier)
    return jsonify(ids=ids), 201


@app.get("/api/assessments/<int:identifier>/reviews")
def revisions(identifier):
    with database.session() as conn:
        return jsonify(
            [
                dict(r)
                for r in database.execute(
                    conn,
                    "SELECT changed,label,note FROM revisions WHERE assessment=? ORDER BY id DESC",
                    (identifier,),
                )
            ]
        )


@app.post("/api/assessments/<int:identifier>/reviews")
def review(identifier):
    data = request.get_json(silent=True)
    if (
        not isinstance(data, dict)
        or data.get("label") not in LABELS
        or not isinstance(data.get("note", ""), str)
        or len(data.get("note", "")) > 600
    ):
        return jsonify(
            error="Choose a damage level and keep the note within 600 characters."
        ), 400
    label, note = data["label"], data.get("note", "").strip()
    with database.session() as conn:
        cur = database.execute(
            conn,
            "UPDATE assessments SET status='Reviewed', reviewed_label=?,note=? WHERE id=?",
            (label, note, identifier),
        )
        if not cur.rowcount:
            abort(404)
        database.execute(
            conn,
            "INSERT INTO revisions(assessment,changed,label,note) VALUES(?,?,?,?)",
            (identifier, now(), label, note),
        )
    return jsonify(status="Reviewed")


@app.get("/api/export.csv")
def export():
    buf = io.StringIO()
    writer = csv.writer(buf)
    with database.session() as conn:
        cursor = database.execute(
            conn,
            "SELECT id,incident,hazard,filename,created,prediction,score,status,reviewed_label,note,model, CASE WHEN EXISTS (SELECT 1 FROM image_pairs WHERE assessment=assessments.id) THEN 'before-and-after' WHEN EXISTS(SELECT 1 FROM scene_regions WHERE assessment=assessments.id) THEN 'marked-scene' ELSE 'after-only' END AS imagery_mode FROM assessments ORDER BY id",
        )
        fields = [v[0] for v in cursor.description]
        writer.writerow(fields)
        for row in cursor:
            writer.writerow(
                [
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for v in (row[key] for key in fields)
                ]
            )
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=damage-atlas.csv"},
    )


@app.get("/examples/<label>.jpg")
def example(label):
    if label not in LABELS:
        abort(404)
    return send_file(ROOT / f"examples/{label}.jpg", mimetype="image/jpeg")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Batch exceeds 32 MB."), 413


if __name__ == "__main__":
    from waitress import serve

    serve(
        app,
        host=os.environ.get("ATLAS_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8742")),
    )
