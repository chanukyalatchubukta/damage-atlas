import random
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from prepare_context import BLIND, TIER3, prepare, get


def run(cache):
    repo = "Nikhil-4-Pal/xBD_Dataset_mine"
    labs = "xbd/tier3/labels/New folder (2)/"
    imgs = "xbd/tier3/images/img2/"
    base = f"https://huggingface.co/datasets/{repo}/resolve/{TIER3}/"
    files = {
        r["rfilename"]
        for r in get(
            f"https://huggingface.co/api/datasets/{repo}/revision/{TIER3}"
        ).json()["siblings"]
    }
    jobs = []
    used = {p.stem for p in (cache / "blind").glob("*/*.json")}
    for event in sorted(BLIND):
        candidates = sorted(
            {
                Path(p).name.removesuffix("_post_disaster.json")
                for p in files
                if p.startswith(labs + event + "_")
                and p.endswith("_post_disaster.json")
            }
            - used
        )
        selected = random.Random(6791).sample(candidates, 36)
        for s in selected:
            jobs.append(
                (cache, ("confirmation", event, s, base + labs, base + imgs, None))
            )
    with ThreadPoolExecutor(max_workers=10) as pool:
        for _ in pool.map(prepare, jobs):
            pass
    print("Completed", len(jobs), "disjoint confirmation scenes", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
