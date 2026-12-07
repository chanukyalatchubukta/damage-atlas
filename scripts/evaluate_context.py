import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import ROOT, LABELS
from context_engine import ScenePredictor, views, tight_view, legacy_scores, TYPES
from resnet_engine import ResidualPredictor
from prepare_context import BLIND


def summarize(y, p):
    y = np.asarray(y)
    pred = np.asarray(p).argmax(1)
    report = classification_report(
        y, pred, labels=range(4), target_names=LABELS, output_dict=True, zero_division=0
    )
    return dict(
        count=len(y),
        correct=int((pred == y).sum()),
        accuracy=float((pred == y).mean()),
        macro_f1=report["macro avg"]["f1-score"],
        confusion=confusion_matrix(y, pred, labels=range(4)).tolist(),
        classes={c: report[c] for c in LABELS},
    )


def select_weight(y, base, p):
    best = -1
    choice = 0
    grid = []
    for w in (0, 0.25, 0.5, 0.75, 1.0):
        m = summarize(y, (1 - w) * base + w * p)
        score = (
            0.5 * m["accuracy"]
            + 0.4 * m["macro_f1"]
            + 0.05 * sum(m["classes"][c]["recall"] for c in LABELS[1:3])
        )
        grid.append(
            dict(weight=w, score=score, accuracy=m["accuracy"], macro_f1=m["macro_f1"])
        )
        if score > best:
            choice, best = w, score
    return choice, grid


def evaluate(cache, directory, cuda):
    if cuda:
        import torch
        import onnxruntime as ort

        ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
    old = ResidualPredictor(ROOT / "models")
    new = ScenePredictor(directory)
    if cuda:
        for session in (old.session, new.session):
            session.set_providers(
                [
                    (
                        "CUDAExecutionProvider",
                        {
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "gpu_mem_limit": 1400000000,
                        },
                    ),
                    "CPUExecutionProvider",
                ]
            )
            assert session.get_providers()[0] == "CUDAExecutionProvider"
    priors = json.loads((ROOT / "models/hazard_priors.json").read_text())
    training = json.loads((directory / "context_training.json").read_text())
    assert not BLIND & {
        s.split("_")[0]
        for s in training["training_scenes"] + training["validation_scenes"]
    }
    valid = set(training["validation_scenes"])
    sets = {
        "validation": [
            p
            for p in sorted((cache / "development").glob("*/*.json"))
            if p.stem in valid
        ],
        "blind": sorted((cache / "blind").glob("*/*.json")),
        "original": sorted((cache / "original").glob("*/*.json")),
    }
    weights = {}
    report = {}
    sample = None
    audit = []
    for split, paths in sets.items():
        truths, records, baseline, scene, tight, lowres = [], [], [], [], [], []
        generic_base, generic_scene, generic_tight = [], [], []
        for p in paths:
            rows = json.loads(p.read_text())
            if not rows:
                continue
            with Image.open(p.with_suffix(".png")) as im:
                source = im.convert("RGB")
            for i in range(0, len(rows), 24):
                group = rows[i : i + 24]
                patch = [views(source, r[2]) for r in group]
                hazards = [TYPES[p.parent.name]] * len(group)
                base = legacy_scores(old, priors, patch, hazards)
                hi = new.predict(patch, hazards)
                crops = new.predict([tight_view(r[2]) for r in patch], hazards)
                baseline.extend(base)
                scene.extend(hi)
                tight.extend(crops)
                if split != "validation":
                    lowres.extend(new.predict(patch, hazards, degraded=True))
                    unknown = ["Unknown"] * len(group)
                    generic_base.extend(old.predict([q[2] for q in patch]))
                    generic_scene.extend(new.predict(patch, unknown))
                    generic_tight.extend(
                        new.predict([tight_view(q[2]) for q in patch], unknown)
                    )
                truths.extend(r[1] for r in group)
                records.extend((p.parent.name, p.stem, r[0]) for r in group)
                if split == "blind" and sample is None:
                    for uid, label, box in group:
                        x, y, X, Y = box
                        if (
                            x >= 8
                            and y >= 8
                            and X <= source.width - 8
                            and Y <= source.height - 8
                            and min(X - x, Y - y) >= 16
                        ):
                            source.save(directory / "context-sample.png")
                            sample = dict(
                                event=p.parent.name,
                                scene=p.stem,
                                uid=uid,
                                box=box,
                                width=source.width,
                                height=source.height,
                                hazard=hazards[0],
                                reference=LABELS[label],
                            )
                            break
        y = np.array(truths)
        baseline, scene, tight = map(np.asarray, (baseline, scene, tight))
        if split == "validation":
            for mode, probs in (("scene", scene), ("tight", tight)):
                weights[mode], grid = select_weight(y, baseline, probs)
                report["validation_" + mode] = grid
            print("Validation weights", weights, flush=True)
            continue
        scores = {
            "baseline": baseline,
            "scene_raw": scene,
            "tight_raw": tight,
            "scene": weights["scene"] * scene + (1 - weights["scene"]) * baseline,
            "tight": weights["tight"] * tight + (1 - weights["tight"]) * baseline,
            "scene_lowpass": weights["scene"] * np.asarray(lowres)
            + (1 - weights["scene"]) * baseline,
        }
        generic_base = np.asarray(generic_base)
        scores["baseline_unknown"] = generic_base
        scores["scene_unknown"] = (
            weights["scene"] * np.asarray(generic_scene)
            + (1 - weights["scene"]) * generic_base
        )
        scores["tight_unknown"] = (
            weights["tight"] * np.asarray(generic_tight)
            + (1 - weights["tight"]) * generic_base
        )
        assert len(set(r[2] for r in records)) == len(y)
        if split == "original":
            with (ROOT / "models/test_predictions.csv").open() as file:
                assert {r[2] for r in records} == {
                    r["building"] for r in csv.DictReader(file)
                }
        report[split] = {k: summarize(y, v) for k, v in scores.items()}
        events = np.array([r[0] for r in records])
        report[split + "_by_event"] = {
            e: {
                k: summarize(y[events == e], v[events == e])
                for k, v in scores.items()
                if k in ("baseline", "scene", "tight")
            }
            for e in sorted(set(events))
        }
        for j, (e, s, uid) in enumerate(records):
            audit.append(
                [
                    split,
                    e,
                    s,
                    uid,
                    LABELS[y[j]],
                    *[LABELS[v[j].argmax()] for v in scores.values()],
                ]
            )
            if uid == sample["uid"]:
                sample.update(
                    prediction=LABELS[scores["scene"][j].argmax()],
                    score=float(scores["scene"][j].max()),
                )
        print(
            split,
            [
                (k, round(v["accuracy"], 4), round(v["macro_f1"], 4))
                for k, v in report[split].items()
            ],
            flush=True,
        )
    config = {"weights": weights, "sample": sample, "report": report}

    config["promote_tight"] = bool(
        weights["tight"] > 0
        and all(
            report[s]["tight"][m] > report[s]["baseline"][m]
            for s in ("original", "blind")
            for m in ("accuracy", "macro_f1")
        )
        and all(
            report["blind"]["tight"]["classes"][c]["recall"]
            >= report["blind"]["baseline"]["classes"][c]["recall"]
            for c in LABELS[1:3]
        )
        and report["blind"]["tight_unknown"]["accuracy"]
        >= report["blind"]["baseline_unknown"]["accuracy"]
    )
    config["model_id"] = hashlib.sha256(
        (directory / "context.onnx").read_bytes()
        + json.dumps(weights, sort_keys=True).encode()
        + (ROOT / "models/resnet18.onnx").read_bytes()
        + (ROOT / "models/hazard_priors.json").read_bytes()
    ).hexdigest()[:12]
    (directory / "context_evaluation.json").write_text(json.dumps(config, indent=2))
    with (directory / "context_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "split",
                "event",
                "scene",
                "building",
                "reference",
                "baseline",
                "scene_raw",
                "tight_raw",
                "scene",
                "tight",
                "scene_lowpass",
                "baseline_unknown",
                "scene_unknown",
                "tight_unknown",
            ]
        )
        writer.writerows(audit)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), "--cuda" in sys.argv)
