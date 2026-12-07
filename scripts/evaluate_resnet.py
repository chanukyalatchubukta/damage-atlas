import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from train import select, batches, labels, LABELS
from resnet_engine import ResidualPredictor
from hazards import adjust, EVENT_TYPES


def main(cache, directory):
    summary = json.loads((directory / "training.json").read_text())
    test = select(cache, "test")
    events = sorted({p.parent.parent.name for p in test})
    assert not set(events).intersection(summary["events"])
    y = labels(test)
    scores = batches(test, ResidualPredictor(directory).predict)
    image_only = scores.argmax(axis=1)
    config_file = directory / "hazard_priors.json"
    config = json.loads(config_file.read_text()) if config_file.exists() else None
    if config:
        scores = adjust(
            scores, [EVENT_TYPES[p.parent.parent.name] for p in test], config
        )
    pred = scores.argmax(axis=1)
    report = dict(
        architecture="ResNet-18",
        known_hazard=config is not None,
        image_only_accuracy=float((image_only == y).mean()),
        labels=LABELS,
        accuracy=float((pred == y).mean()),
        correct=int((pred == y).sum()),
        macro_f1=float(f1_score(y, pred, average="macro")),
        target=0.8,
        test_count=len(test),
        train_count=summary["train_buildings"],
        validation_count=summary["validation_buildings"],
        train_events=summary["events"],
        test_events=events,
        train_scenes=summary["train_scenes"],
        test_scenes=len({p.parent for p in test}),
        confusion=confusion_matrix(y, pred, labels=range(4)).tolist(),
        classes=classification_report(
            y,
            pred,
            labels=range(4),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        majority_baseline=float((y == 0).mean()),
        model_id=hashlib.sha256(
            (directory / "resnet18.onnx").read_bytes()
            + (config_file.read_bytes() if config else b"")
        ).hexdigest()[:12],
    )
    report["by_event"] = {}
    for event in events:
        mask = np.array([p.parent.parent.name == event for p in test])
        report["by_event"][event] = {
            "count": int(mask.sum()),
            "accuracy": float((pred[mask] == y[mask]).mean()),
        }
    with (directory / "test_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["event", "scene", "building", "reference", "prediction", "score"]
        )
        for p, ref, guess, conf in zip(test, y, pred, scores.max(axis=1)):
            writer.writerow(
                [
                    p.parent.parent.name,
                    p.parent.name,
                    p.stem.split("_", 1)[1],
                    LABELS[ref],
                    LABELS[guess],
                    float(conf),
                ]
            )
    (directory / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(
        "Correct",
        report["correct"],
        "of",
        len(test),
        "accuracy",
        report["accuracy"],
        "macro F1",
        report["macro_f1"],
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
