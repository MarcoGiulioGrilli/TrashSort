"""Convert the final Keras model of Milestone 2 to TensorFlow Lite and check that both give the same predictions.

Usage (from the repository root):
  python training/convert_to_tflite.py \
      --keras model/trashsort_mobilenetv2.keras \
      --out   model/trashsort_mobilenetv2.tflite \
      --data  data/trashnet
The check runs both models on the test split (same split as training: seed 42, 70/15/15, stratified).
"""
import argparse, os
from pathlib import Path
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def preprocess(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((224, 224), Image.NEAREST)
    return (np.asarray(im, np.float32) / 127.5 - 1.0)[None]


def test_split(data):
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((Path(data) / c).glob("*.jpg")):
            paths.append(p); labels.append(i)
    labels = np.array(labels); idx = np.arange(len(paths))
    _, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=42)
    _, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=42)
    return [paths[i] for i in te], labels[te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keras", default="model/trashsort_mobilenetv2.keras")
    ap.add_argument("--out", default="model/trashsort_mobilenetv2.tflite")
    ap.add_argument("--data", default="data/trashnet")
    a = ap.parse_args()
    model = tf.keras.models.load_model(a.keras)
    tfl = tf.lite.TFLiteConverter.from_keras_model(model).convert()   # no quantization
    Path(a.out).write_bytes(tfl)
    print(f"written {a.out} ({len(tfl) / 1e6:.1f} MB)")
    it = tf.lite.Interpreter(model_path=a.out); it.allocate_tensors()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    paths, y = test_split(a.data)
    same = correct = 0
    for p, t in zip(paths, y):
        x = preprocess(p)
        k = int(np.argmax(model(x, training=False)))
        it.set_tensor(i_in, x); it.invoke(); l = int(np.argmax(it.get_tensor(i_out)))
        same += k == l; correct += l == t
    print(f"test images: {len(y)}  identical predictions: {same}/{len(y)}  TFLite accuracy: {correct / len(y):.3f}")


if __name__ == "__main__":
    main()
