from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


class ResidualPredictor:
    def __init__(self, model_dir):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(Path(model_dir) / "resnet18.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, images):
        rgb = (
            np.stack(
                [
                    np.asarray(
                        ImageOps.exif_transpose(im)
                        .convert("RGB")
                        .resize((80, 80), Image.Resampling.BILINEAR)
                    )
                    for im in images
                ]
            ).astype("float32")
            / 255
        )
        pixels = (rgb - np.array([0.485, 0.456, 0.406], dtype="float32")) / np.array(
            [0.229, 0.224, 0.225], dtype="float32"
        )
        logits = self.session.run(None, {"data": pixels.transpose(0, 3, 1, 2)})[0]
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        return scores / scores.sum(axis=1, keepdims=True)
