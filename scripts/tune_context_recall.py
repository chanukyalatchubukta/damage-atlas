import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from evaluate_context import (
    ROOT,
    ScenePredictor,
    ResidualPredictor,
    legacy_scores,
    views,
    TYPES,
    LABELS,
    summarize,
)


def reweight(scores, factors):
    scaled = scores * np.asarray(factors)
    return scaled / scaled.sum(axis=1, keepdims=True)


def run(cache, directory, cuda):
    if cuda:
        import torch, onnxruntime as ort

        ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
    new = ScenePredictor(directory)
    old = ResidualPredictor(ROOT / "models")
    if cuda:
        for session in (new.session, old.session):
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
    config = json.loads((directory / "context_evaluation.json").read_text())
    w = config["weights"]["scene"]
    valid = set(
        json.loads((directory / "context_training.json").read_text())[
            "validation_scenes"
        ]
    )
    splits = {
        "validation": [
            p
            for p in sorted((cache / "development").glob("*/*.json"))
            if p.stem in valid
        ]
    }
    for name in ("blind", "original", "confirmation"):
        splits[name] = sorted((cache / name).glob("*/*.json"))
    assert len(splits["confirmation"]) == 108
    assert not {p.stem for p in splits["confirmation"]} & {
        p.stem for p in splits["blind"]
    }
    report = {}
    factors = None
    ids_seen = set()
    predictions = []
    for split, paths in splits.items():
        truths, old_p, new_p, metadata = [], [], [], []
        for path in paths:
            rows = json.loads(path.read_text())
            if not rows:
                continue
            with Image.open(path.with_suffix(".png")) as im:
                source = im.convert("RGB")
            for i in range(0, len(rows), 24):
                batch = rows[i : i + 24]
                patches = [views(source, r[2]) for r in batch]
                hazards = [TYPES[path.parent.name]] * len(batch)
                base = legacy_scores(old, priors, patches, hazards)
                old_p.extend(base)
                new_p.extend((1 - w) * base + w * new.predict(patches, hazards))
                truths.extend(r[1] for r in batch)
                metadata.extend((path.parent.name, path.stem, r[0]) for r in batch)
        uid = {r[2] for r in metadata}
        assert not ids_seen & uid
        ids_seen.update(uid)
        y = np.array(truths)
        base, standard = np.array(old_p), np.array(new_p)
        reference, plain = summarize(y, base), summarize(y, standard)
        if split == "validation":

            def recalls(m):
                return np.array([m["classes"][s]["recall"] for s in LABELS[1:3]])

            target = np.maximum(recalls(reference), recalls(plain)) + 0.08
            candidates = []
            for minor in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0):
                for major in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0):
                    scales = [1.0, minor, major, 1.0]
                    m = summarize(y, reweight(standard, scales))
                    feasible = bool(
                        np.all(recalls(m) >= target)
                        and m["accuracy"] >= plain["accuracy"] - 0.04
                    )
                    utility = (
                        0.5 * m["accuracy"]
                        + 0.35 * m["macro_f1"]
                        + 0.15 * recalls(m).min()
                    )
                    candidates.append(
                        (
                            (feasible, m["accuracy"] if feasible else utility, utility),
                            scales,
                        )
                    )
            factors = max(candidates, key=lambda item: item[0])[1]
            print("Validation factors", factors, flush=True)
        scores = {
            "baseline": base,
            "scene": standard,
            "sensitivity": reweight(standard, factors),
        }
        report[split] = {k: summarize(y, v) for k, v in scores.items()}
        if split != "validation":
            for i, (event, scene, uid) in enumerate(metadata):
                predictions.append(
                    [
                        split,
                        event,
                        scene,
                        uid,
                        LABELS[y[i]],
                        *[LABELS[v[i].argmax()] for v in scores.values()],
                    ]
                )
                if uid == config["sample"]["uid"]:
                    config["sample"]["sensitivity_score"] = float(
                        scores["sensitivity"][i].max()
                    )
                    config["sample"]["sensitivity_prediction"] = LABELS[
                        scores["sensitivity"][i].argmax()
                    ]
        print(
            split,
            [
                (
                    k,
                    round(m["accuracy"], 4),
                    round(m["classes"][LABELS[1]]["recall"], 4),
                    round(m["classes"][LABELS[2]]["recall"], 4),
                )
                for k, m in report[split].items()
            ],
            flush=True,
        )
    config["sensitivity"] = {"factors": factors, "comparison": report}
    (directory / "context_evaluation.json").write_text(json.dumps(config, indent=2))
    with (directory / "context_confirmation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "event",
                "scene",
                "building",
                "reference",
                "baseline",
                "scene",
                "sensitivity",
            ]
        )
        writer.writerows(predictions)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "--cuda" in sys.argv)
