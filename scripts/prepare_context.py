import csv
import io
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from prepare import LABELS, REV, get

ROOT = Path(__file__).resolve().parents[1]
BLIND = {"tuscaloosa-tornado", "woolsey-fire", "sunda-tsunami"}
SKIP = {"joplin-tornado", "nepal-flooding", "hurricane-florence", "santa-rosa-wildfire"}
TIER3 = "8e589778919b86c95910e388a397e50fdfdfa26e"
SOURCES = [
    ("aryananand/xBD", REV, "train/labels/", "train/images/"),
    (
        "Nikhil-4-Pal/xBD_Dataset_mine",
        TIER3,
        "xbd/tier3/labels/New folder/",
        "xbd/tier3/images/img1/",
    ),
    (
        "Nikhil-4-Pal/xBD_Dataset_mine",
        TIER3,
        "xbd/tier3/labels/New folder (2)/",
        "xbd/tier3/images/img2/",
    ),
]


def tasks():
    seen = set()
    for repo, rev, labs, imgs in SOURCES:
        files = {
            v["rfilename"]
            for v in get(
                f"https://huggingface.co/api/datasets/{repo}/revision/{rev}"
            ).json()["siblings"]
        }
        groups = defaultdict(list)
        for path in sorted(files):
            if path.startswith(labs) and path.endswith("_post_disaster.json"):
                scene = Path(path).name.removesuffix("_post_disaster.json")
                event = scene.split("_")[0]
                if event not in SKIP and imgs + scene + "_post_disaster.png" in files:
                    groups[event].append(scene)
        base = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/"
        for event, group in sorted(groups.items()):
            selected = random.Random(230).sample(
                group, min(len(group), 36 if event in BLIND else 55)
            )
            for scene in selected:
                if scene in seen:
                    continue
                seen.add(scene)
                yield (
                    "blind" if event in BLIND else "development",
                    event,
                    scene,
                    base + labs,
                    base + imgs,
                    None,
                )
    archived = defaultdict(set)
    with (ROOT / "models/test_predictions.csv").open() as f:
        for row in csv.DictReader(f):
            archived[row["scene"]].add(row["building"])
    base = f"https://huggingface.co/datasets/aryananand/xBD/resolve/{REV}/test/"
    for scene, ids in archived.items():
        yield (
            "original",
            scene.split("_")[0],
            scene,
            base + "labels/",
            base + "images/",
            ids,
        )


def prepare(job):
    cache, (split, event, scene, labels, images, ids) = job
    folder = cache / split / event
    dest = folder / (scene + ".json")
    if dest.exists():
        return
    source = get(labels + scene + "_post_disaster.json").json()
    buildings = []
    for f in source["features"]["xy"]:
        p = f["properties"]
        if p.get("subtype") not in LABELS or (ids is not None and p["uid"] not in ids):
            continue
        vals = list(
            map(float, re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", f["wkt"]))
        )
        xs, ys = vals[::2], vals[1::2]
        box = [min(xs), min(ys), max(xs), max(ys)]
        if min(box[2] - box[0], box[3] - box[1]) >= 7:
            buildings.append([p["uid"], LABELS.index(p["subtype"]), box])
    if ids is not None:
        assert len(buildings) == len(ids)
    else:
        buildings = random.Random(scene).sample(buildings, min(len(buildings), 90))
    folder.mkdir(parents=True, exist_ok=True)
    if buildings:
        raw = get(images + scene + "_post_disaster.png").content
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        (folder / (scene + ".png")).write_bytes(raw)
    dest.write_text(json.dumps(buildings))


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    jobs = list(tasks())
    random.Random(230).shuffle(jobs)
    print("Planned scenes", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, _ in enumerate(pool.map(prepare, [(cache, j) for j in jobs]), 1):
            if i % 50 == 0:
                print("Prepared", i, flush=True)
