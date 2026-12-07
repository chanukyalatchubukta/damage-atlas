import copy
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from sklearn.metrics import f1_score
from PIL import Image
from train import select, labels


def main(cache, weights, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = nn.Linear(512, 4)
    model.to(dev)
    paths = select(cache, "train")
    scenes = sorted({p.parent for p in paths})
    validation = set(random.Random(42).sample(scenes, max(1, len(scenes) // 8)))
    valid = np.array([i for i, p in enumerate(paths) if p.parent in validation])
    train = np.array([i for i, p in enumerate(paths) if p.parent not in validation])
    print(
        "Buildings",
        len(train),
        "training,",
        len(valid),
        "validation; device",
        dev,
        flush=True,
    )
    targets = torch.tensor(labels(paths), dtype=torch.long)

    front = nn.Sequential(
        model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2
    ).eval()
    tail = nn.Sequential(
        model.layer3, model.layer4, model.avgpool, nn.Flatten(), model.fc
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    tensor = None
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            group = []
            for path in paths[i : i + 32]:
                with Image.open(path) as im:
                    group.append(
                        np.asarray(
                            im.convert("RGB").resize(
                                (80, 80), Image.Resampling.BILINEAR
                            )
                        )
                    )
            rgb = (
                torch.from_numpy(np.stack(group)).to(dev).permute(0, 3, 1, 2).float()
                / 255
            )
            activations = front((rgb - mean) / std).cpu().half()
            if tensor is None:
                tensor = torch.from_numpy(
                    np.memmap(
                        out / "activations.tmp",
                        mode="w+",
                        dtype="float16",
                        shape=(len(paths), *activations.shape[1:]),
                    )
                )
            tensor[i : i + len(group)] = activations
    optimizer = torch.optim.AdamW(tail.parameters(), lr=0.00018, weight_decay=0.01)
    best_score = -1
    trace = []
    for epoch in range(8):
        tail.train()
        for ids in np.array_split(rng.permutation(train), max(1, len(train) // 32)):
            x = tensor[ids].to(dev).float()
            if rng.random() < 0.5:
                x = x.flip((-1,))
            with torch.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                logits = tail(x).float()
            loss = nn.functional.cross_entropy(
                logits, targets[ids].to(dev), label_smoothing=0.035
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        tail.eval()
        with torch.no_grad():
            pred = np.concatenate(
                [
                    tail(tensor[ids].to(dev).float()).argmax(1).cpu().numpy()
                    for ids in np.array_split(valid, max(1, len(valid) // 32))
                ]
            )
        truth = targets[valid].numpy()
        acc = float((pred == truth).mean())
        macro = float(f1_score(truth, pred, average="macro"))
        score = (acc + macro) / 2
        trace.append(dict(epoch=epoch + 1, accuracy=acc, macro_f1=macro))
        print(trace[-1], flush=True)
        if score > best_score:
            best_score = score
            best = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
        if epoch == 3:
            for group in optimizer.param_groups:
                group["lr"] *= 0.35
    model.cpu().eval()
    model.load_state_dict(best)
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 80, 80),
        str(out / "resnet18.onnx"),
        opset_version=17,
        input_names=["data"],
        output_names=["logits"],
        dynamic_axes={"data": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    (out / "training.json").write_text(
        json.dumps(
            dict(
                train_buildings=len(train),
                validation_buildings=len(valid),
                train_scenes=len(scenes) - len(validation),
                validation_scenes=len(validation),
                events=sorted({p.parent.parent.name for p in paths}),
                trace=trace,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
