"""Inference service: loads the TrashSort model (TFLite) and classifies one image."""
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:  # LiteRT (new name of the TFLite runtime); fall back to TensorFlow if it is installed instead
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover
    from tensorflow.lite.python.interpreter import Interpreter

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 224


class Classifier:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.interpreter = Interpreter(model_path=str(self.model_path), num_threads=2)
        self.interpreter.allocate_tensors()
        self._in = self.interpreter.get_input_details()[0]["index"]
        self._out = self.interpreter.get_output_details()[0]["index"]

    @staticmethod
    def preprocess(image_bytes: bytes) -> np.ndarray:
        """Same preprocessing as in training: RGB, 224x224 (nearest), scaled to [-1, 1]."""
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")       # respect phone photo orientation
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        x = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        return x[None]

    def predict(self, image_bytes: bytes) -> dict:
        x = self.preprocess(image_bytes)
        t0 = time.perf_counter()
        self.interpreter.set_tensor(self._in, x)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self._out)[0].astype(float)
        latency_ms = (time.perf_counter() - t0) * 1000
        order = np.argsort(probs)[::-1]
        return {
            "probabilities": {c: round(float(probs[i]), 4) for i, c in enumerate(CLASSES)},
            "top": [{"class": CLASSES[i], "probability": round(float(probs[i]), 4)} for i in order[:2]],
            "inference_ms": round(latency_ms, 1),
        }
