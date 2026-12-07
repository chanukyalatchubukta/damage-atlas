import concurrent.futures
import io
import math
import random
import re
import sys
import time
from pathlib import Path
import requests
from PIL import Image

REV = "b98724026e844e1fccd879c95e9f09f03c56e6f8"
BASE = f"https://huggingface.co/datasets/aryananand/xBD/resolve/{REV}/"
TEST = {"santa-rosa-wildfire", "hurricane-florence"}
LABELS = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def get(url):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(path):
    scene = Path(path).stem.replace("_post_disaster", "")
    event = scene.split("_")[0]
    folder = cache / ("test" if event in TEST else "train") / event / scene
    if (folder / "complete").exists():
        return
    features = get(BASE + path).json()["features"]["xy"]
    features = [f for f in features if f["properties"].get("subtype") in LABELS]
    folder.mkdir(parents=True, exist_ok=True)
    if features:
        image_path = path.replace("/labels/", "/images/").replace(".json", ".png")
        raw = get(BASE + image_path).content
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        for f in features:
            coords = [
                float(v)
                for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", f["wkt"])
            ]
            xs, ys = coords[::2], coords[1::2]
            left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
            if min(right - left, bottom - top) < 7:
                continue
            pad = 0.12 * max(right - left, bottom - top)
            crop = img.crop(
                (
                    max(0, math.floor(left - pad)),
                    max(0, math.floor(top - pad)),
                    min(img.width, math.ceil(right + pad)),
                    min(img.height, math.ceil(bottom + pad)),
                )
            )
            crop.thumbnail((256, 256))
            props = f["properties"]
            crop.save(folder / f"{props['subtype']}_{props['uid']}.jpg", quality=90)
    (folder / "complete").touch()


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    catalog = get(
        f"https://huggingface.co/api/datasets/aryananand/xBD/revision/{REV}"
    ).json()["siblings"]
    groups = {}
    for item in catalog:
        path = item["rfilename"]
        if "/labels/" in path and path.endswith("_post_disaster.json"):
            event = Path(path).name.split("_")[0]
            split = "test" if event in TEST else "train"
            if path.startswith(split + "/"):
                groups.setdefault(event, []).append(path)
    paths = []
    for event, group in sorted(groups.items()):
        rng = random.Random(42)
        limit = 35 if event in TEST or "--baseline" in sys.argv else 110
        original = random.Random(42).sample(sorted(group), min(len(group), 35))
        paths.extend(
            sorted(
                set(original) | set(rng.sample(sorted(group), min(len(group), limit)))
            )
        )
    random.Random(42).shuffle(paths)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for i, _ in enumerate(pool.map(prepare, paths), 1):
            if i % 20 == 0:
                print(i, "/", len(paths), flush=True)
