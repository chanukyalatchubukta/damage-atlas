import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import LABELS


def select(cache, split):
    paths = []
    for marker in sorted((cache / split).glob("*/*/complete")):
        files = sorted(marker.parent.glob("*.jpg"))
        rng = random.Random(marker.parent.name)
        paths.extend(rng.sample(files, min(100, len(files))))
    return paths


def batches(paths, function):
    results = []
    for i in range(0, len(paths), 48):
        images = []
        for path in paths[i : i + 48]:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        results.append(function(images))
    return np.concatenate(results)


def labels(paths):
    return np.array([LABELS.index(p.name.split("_")[0]) for p in paths])
