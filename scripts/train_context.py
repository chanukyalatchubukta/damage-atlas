import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from PIL import Image
from sklearn.metrics import f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from context_engine import tight_view, views, tensors, TYPES, CONTEXT_HAZARDS


def pool(x, mask, kernel):
    m = F.avg_pool2d(mask, kernel_size=kernel)
    return (x * m).sum((2, 3)) / m.sum((2, 3)).clamp_min(1e-5)


class SceneNet(nn.Module):
    def __init__(self, weights):
        super().__init__()
        cnn = resnet50()
        result = cnn.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True), strict=False
        )
        assert (
            set(result.missing_keys) <= {"fc.weight", "fc.bias"}
            and not result.unexpected_keys
        )
        self.stem = nn.Sequential(cnn.conv1, cnn.bn1, cnn.relu, cnn.maxpool, cnn.layer1)
        self.stage2 = cnn.layer2
        self.stage3 = cnn.layer3
        self.stage4 = cnn.layer4
        self.local = nn.Sequential(nn.LayerNorm(1792), nn.Linear(1792, 192), nn.ReLU())
        self.scene = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 192), nn.ReLU())
        self.hazard = nn.Embedding(len(CONTEXT_HAZARDS), 24)
        self.head = nn.Sequential(
            nn.Linear(408, 192), nn.ReLU(), nn.Dropout(0.25), nn.Linear(192, 4)
        )

    def encode(self, rgb, mask):
        one = self.stem(rgb)
        two = self.stage2(one)
        three = self.stage3(two)
        evidence = torch.cat(
            [pool(one, mask, 4), pool(two, mask, 8), pool(three, mask, 16)], dim=1
        )
        return F.avg_pool2d(three, 2), evidence

    def classify(self, spatial, evidence, hazard):
        global_features = self.stage4(spatial).mean((2, 3))
        return self.head(
            torch.cat(
                [
                    self.scene(global_features),
                    self.local(evidence),
                    self.hazard(hazard),
                ],
                dim=1,
            )
        )

    def forward(self, rgb, mask, hazard):
        spatial, evidence = self.encode(rgb, mask)
        return self.classify(spatial, evidence, hazard)


def train(cache, weights, out, old_cache):
    assert (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        == "da43d987dfaa6e0d481c8633205dc1a16a4296c32492fe1718b4cfd17735eb05"
    )
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(230)
    torch.set_num_threads(2)
    rng = np.random.default_rng(230)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = SceneNet(weights).to(dev).eval()
    files = sorted((cache / "development").glob("*/*.json"))
    old_scenes = {p.parent.name for p in (old_cache / "train").glob("*/*/complete")}
    if not old_scenes:
        raise ValueError(
            "Provide the original training crop cache for scene-disjoint validation."
        )
    validation = set()
    for event in sorted({p.parent for p in files}):
        candidates = [
            p for p in files if p.parent == event and p.stem not in old_scenes
        ]
        count = sum(p.parent == event for p in files)
        validation.update(
            random.Random(230).sample(
                candidates, min(len(candidates), max(1, count // 6))
            )
        )
    rows = [json.loads(p.read_text()) for p in files]
    total = sum(map(len, rows))
    y, valid, codes = [], [], []
    print("Encoding", total, "native scene windows on", dev, flush=True)
    spatial = torch.from_numpy(
        np.memmap(
            out / "maps.tmp", mode="w+", dtype="float16", shape=(total, 1024, 5, 5)
        )
    )
    local = torch.empty(total, 1792, dtype=torch.float16)
    offset = 0
    with torch.no_grad():
        for path, buildings in zip(files, rows):
            if not buildings:
                continue
            with Image.open(path.with_suffix(".png")) as src:
                scene = src.convert("RGB")
            for start in range(0, len(buildings), 32):
                batch = buildings[start : start + 32]
                patches = [views(scene, box) for _, _, box in batch]
                if path not in validation:
                    patches = [
                        tight_view(p[2]) if rng.random() < 0.35 else p for p in patches
                    ]
                rgb, mask = tensors(patches)
                a, b = net.encode(
                    torch.from_numpy(rgb).to(dev), torch.from_numpy(mask).to(dev)
                )
                end = offset + len(batch)
                spatial[offset:end] = a.cpu().half()
                local[offset:end] = b.cpu().half()
                y.extend(r[1] for r in batch)
                valid.extend([path in validation] * len(batch))
                codes.extend(
                    [CONTEXT_HAZARDS.index(TYPES[path.parent.name])] * len(batch)
                )
                offset = end
    ids = np.flatnonzero(~np.array(valid))
    vids = np.flatnonzero(valid)
    ys = torch.tensor(y)
    hazards = torch.tensor(codes)
    counts = np.bincount(ys[ids].numpy(), minlength=4)
    weights = torch.tensor(
        (counts.max() / counts) ** 0.18, dtype=torch.float32, device=dev
    )
    print(
        "Training",
        len(ids),
        "validation",
        len(vids),
        "class counts",
        counts.tolist(),
        flush=True,
    )
    trainable = (
        list(net.stage4.parameters())
        + list(net.local.parameters())
        + list(net.scene.parameters())
        + list(net.hazard.parameters())
        + list(net.head.parameters())
    )
    optimizer = torch.optim.AdamW(trainable, lr=0.00018, weight_decay=0.02)
    trace = []
    best = -1
    for epoch in range(9):
        net.train()
        for ix in np.array_split(rng.permutation(ids), max(1, len(ids) // 48)):
            h = hazards[ix].clone()
            h[torch.rand(len(ix)) < 0.20] = 0
            with torch.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                pred = net.classify(
                    spatial[ix].to(dev).float(), local[ix].to(dev).float(), h.to(dev)
                ).float()
            loss = F.cross_entropy(
                pred, ys[ix].to(dev), weight=weights, label_smoothing=0.025
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            preds = np.concatenate(
                [
                    net.classify(
                        spatial[ix].to(dev).float(),
                        local[ix].to(dev).float(),
                        hazards[ix].to(dev),
                    )
                    .argmax(1)
                    .cpu()
                    .numpy()
                    for ix in np.array_split(vids, max(1, len(vids) // 48))
                ]
            )
        truth = ys[vids].numpy()
        acc = float((truth == preds).mean())
        mf = f1_score(truth, preds, average="macro")
        recalls = recall_score(
            truth, preds, labels=range(4), average=None, zero_division=0
        )
        score = 0.5 * acc + 0.4 * mf + 0.1 * recalls[1:3].mean()
        trace.append(
            dict(
                epoch=epoch + 1,
                accuracy=acc,
                macro_f1=mf,
                recall=recalls.tolist(),
                score=score,
            )
        )
        print(trace[-1], flush=True)
        if score > best:
            best = score
            torch.save(net.state_dict(), out / "best.pt")
        if epoch == 4:
            for g in optimizer.param_groups:
                g["lr"] *= 0.33
    net.cpu().eval()
    net.load_state_dict(
        torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    )
    dummy = torch.zeros(1, 3, 160, 160)
    torch.onnx.export(
        net,
        (dummy, dummy[:, :1], torch.zeros(1, dtype=torch.long)),
        str(out / "context.onnx"),
        opset_version=17,
        input_names=["rgb", "mask", "hazard"],
        output_names=["logits"],
        dynamic_axes={k: {0: "batch"} for k in ("rgb", "mask", "hazard", "logits")},
        dynamo=False,
    )
    (out / "context_training.json").write_text(
        json.dumps(
            dict(
                train_count=len(ids),
                validation_count=len(vids),
                train_counts=counts.tolist(),
                trace=trace,
                validation_scenes=sorted(p.stem for p in validation),
                training_scenes=[p.stem for p in files if p not in validation],
            ),
            indent=2,
        )
    )
    del spatial
    (out / "maps.tmp").unlink()


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:5]))
