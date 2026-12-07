import math
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from hazards import HAZARDS, EVENT_TYPES, adjust

SIZE = 160
CONTEXT_HAZARDS = HAZARDS + ["Tornado"]
TYPES = {
    **EVENT_TYPES,
    "tuscaloosa-tornado": "Tornado",
    "moore-tornado": "Tornado",
    "woolsey-fire": "Wildfire",
    "sunda-tsunami": "Tsunami",
    "pinery-bushfire": "Wildfire",
    "portugal-wildfire": "Wildfire",
    "lower-puna-volcano": "Volcano",
}


def views(scene, box):
    x, y, X, Y = box
    cx, cy = (x + X) / 2, (y + Y) / 2
    side = max(SIZE, math.ceil(3 * max(X - x, Y - y)))

    left = max(0, min(round(cx - side / 2), scene.width - side))
    top = max(0, min(round(cy - side / 2), scene.height - side))
    right, bottom = min(left + side, scene.width), min(top + side, scene.height)
    rgb = scene.crop((left, top, right, bottom)).resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR
    )
    sx = SIZE / (right - left)
    sy = SIZE / (bottom - top)
    rect = (
        max(0, math.floor((x - left) * sx)),
        max(0, math.floor((y - top) * sy)),
        min(SIZE, math.ceil((X - left) * sx)),
        min(SIZE, math.ceil((Y - top) * sy)),
    )
    mask = np.zeros((1, SIZE, SIZE), np.float32)
    mask[:, rect[1] : rect[3], rect[0] : rect[2]] = 1
    pad = 0.12 * max(X - x, Y - y)
    tight = scene.crop(
        (
            max(0, math.floor(x - pad)),
            max(0, math.floor(y - pad)),
            min(scene.width, math.ceil(X + pad)),
            min(scene.height, math.ceil(Y + pad)),
        )
    )
    return rgb, mask, tight, rect


def tight_view(im):

    rgb = im.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    mask = np.zeros((1, SIZE, SIZE), np.float32)
    mask[:, 16:-16, 16:-16] = 1
    return rgb, mask, im, (16, 16, SIZE - 16, SIZE - 16)


def tensors(patches, degraded=False):
    images = [p[0] for p in patches]
    if degraded:
        images = [
            im.resize((80, 80), Image.Resampling.BILINEAR).resize(
                (SIZE, SIZE), Image.Resampling.BILINEAR
            )
            for im in images
        ]
    pixels = np.stack([np.asarray(im) for im in images]).astype("float32") / 255
    pixels = (pixels - np.array([0.485, 0.456, 0.406], dtype="float32")) / np.array(
        [0.229, 0.224, 0.225], dtype="float32"
    )
    return pixels.transpose(0, 3, 1, 2), np.stack([p[1] for p in patches])


class ScenePredictor:
    def __init__(self, model_dir):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(Path(model_dir) / "context.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, patches, hazards, degraded=False):
        pixels, mask = tensors(patches, degraded)
        codes = np.array([CONTEXT_HAZARDS.index(h) for h in hazards], dtype=np.int64)
        logits = self.session.run(None, {"rgb": pixels, "mask": mask, "hazard": codes})[
            0
        ]
        exp = np.exp(logits - logits.max(1, keepdims=True))
        return exp / exp.sum(1, keepdims=True)


def legacy_scores(model, prior, patches, hazards):
    base = model.predict([p[2] for p in patches])
    return adjust(base, [h if h in HAZARDS else "Unknown" for h in hazards], prior)
