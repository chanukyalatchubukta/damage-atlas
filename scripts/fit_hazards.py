import json
import random
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from train import batches, labels, select
from resnet_engine import ResidualPredictor
from hazards import EVENT_TYPES, adjust


def main(cache, directory):
    paths = select(cache, "train")
    scenes = sorted({p.parent for p in paths})
    validation = set(random.Random(42).sample(scenes, max(1, len(scenes) // 8)))
    fit = [p for p in paths if p.parent not in validation]
    val = [p for p in paths if p.parent in validation]
    hazard = lambda p: EVENT_TYPES[p.parent.parent.name]

    def dist(items):
        counts = np.bincount(labels(items), minlength=4) + 1.0
        return counts / counts.sum()

    config = {
        "ratios": {
            h: (dist([p for p in fit if hazard(p) == h]) / dist(fit)).tolist()
            for h in sorted({hazard(p) for p in fit})
        }
    }
    probs = batches(val, ResidualPredictor(directory).predict)
    truth = labels(val)
    config["validation"] = []
    for strength in (0, 0.25, 0.5, 0.75, 1):
        config["strength"] = strength
        pred = adjust(probs, [hazard(p) for p in val], config).argmax(axis=1)
        accuracy = float((pred == truth).mean())
        macro = float(f1_score(truth, pred, average="macro"))
        config["validation"].append(
            {"strength": strength, "accuracy": accuracy, "macro_f1": macro}
        )
    best = max(config["validation"], key=lambda v: v["accuracy"] + v["macro_f1"])
    config["strength"] = best["strength"]
    (directory / "hazard_priors.json").write_text(json.dumps(config, indent=2))
    print("Validation choice", best, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
