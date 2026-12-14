"""TrashSort - Milestone 2: fine-tuning MobileNetV2 on TrashNet with a Design of Experiments.

Final design: 3^2 full factorial with blocks (5 blocks = 5 repetitions), 45 runs.
  A  learning rate of the fine-tuning phase : 1e-4 | 1e-5 | 1e-6   (pass them with --lrs)
  B  fine-tuned layers (top of MobileNetV2)  : 11 (block_16 + Conv_1) | 38 (block_13..16 + Conv_1)
                                               | 64 (block_10..16 + Conv_1)
  Batch size is a contextual variable (32).
  Block: repetition r = 1..5. Each block trains its own classification head (phase 1, seed r);
         the 9 treatments of the block start from that head and run in random order.
Response variable: macro F1-score on the validation split (also logged: accuracy, test metrics, epochs, time).
Preliminary runs (results/preliminary/) used the default levels 1e-3 | 1e-4 | 1e-5 and 3e-4.

Usage (from the repository root):
  python training/doe.py prepare --data data/trashnet --weights weights/mobilenet_v2_1.0_224_no_top.h5
  python training/doe.py run     --lrs 1e-4 1e-5 1e-6          # 45 runs -> results/results.csv
  python training/doe.py final   --lr 1e-4 --layers 11 --batch 32   # -> results/trashsort_mobilenetv2.keras
"""
import argparse, json, os, random, time
from pathlib import Path

import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG = 224
SPLIT_SEED = 42                 # contextual: the split is the same for every run
CUT_IN = "block_10_expand"
CUTS = {11: "block_16_expand", 38: "block_13_expand", 64: "block_10_expand"}
LEVELS = {"lr": [1e-3, 1e-4, 1e-5], "layers": [11, 38, 64], "batch": [32]}
MAX_EPOCHS_HEAD, MAX_EPOCHS_FT, PATIENCE = 30, 15, 3
WORK = Path(__file__).resolve().parent.parent / "work"
RESULTS = Path(__file__).resolve().parent.parent / "results" / "results.csv"


def set_seed(s):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)
    tf.keras.utils.set_random_seed(s)


def backbone(weights):
    return tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights=weights)


# ---------------------------------------------------------------- prepare
def prepare(data_dir, weights):
    WORK.mkdir(parents=True, exist_ok=True)
    paths, labels = [], []
    for c, name in enumerate(CLASSES):
        for f in sorted((Path(data_dir) / name).glob("*.jpg")):
            paths.append(str(f)); labels.append(c)
    labels = np.array(labels)
    idx = np.arange(len(paths))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SPLIT_SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=SPLIT_SEED)
    split = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}

    def load(p):
        img = tf.keras.utils.load_img(p, target_size=(IMG, IMG))
        return tf.keras.applications.mobilenet_v2.preprocess_input(tf.keras.utils.img_to_array(img))

    base = backbone(weights)
    lower = tf.keras.Model(base.input, base.get_layer(CUT_IN).input)   # frozen part, cached once
    feats = np.zeros((len(paths), 14, 14, 64), np.float32)
    for i in range(0, len(paths), 64):
        batch = np.stack([load(p) for p in paths[i:i + 64]])
        feats[i:i + 64] = lower(batch, training=False).numpy()
    np.save(WORK / "cut_features.npy", feats)
    np.save(WORK / "labels.npy", labels)
    json.dump({"paths": paths, "split": split, "weights": None if weights in (None, "none") else str(weights)}, open(WORK / "meta.json", "w"))
    counts = {s: np.bincount(labels[v], minlength=6).tolist() for s, v in split.items()}
    print("split class counts", counts)


def load_work():
    feats = np.load(WORK / "cut_features.npy"); labels = np.load(WORK / "labels.npy")
    meta = json.load(open(WORK / "meta.json"))
    s = {k: np.array(v) for k, v in meta["split"].items()}
    return feats, labels, s, meta


# ---------------------------------------------------------------- model
def upper_model(weights):
    base = backbone(weights)
    return tf.keras.Model(base.get_layer(CUT_IN).input, base.output, name="mobilenetv2_top")


def build(weights, seed):
    """Upper part of MobileNetV2 (from block_10) + classification head, input = cached 14x14x64 tensor."""
    set_seed(seed)
    top = upper_model(weights)
    inp = tf.keras.Input((14, 14, 64))
    x = top(inp, training=False)            # BatchNorm stays in inference mode (Keras transfer-learning guide)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    out = tf.keras.layers.Dense(6, activation="softmax")(x)
    return tf.keras.Model(inp, out), top


def set_trainable(top, n_layers):
    top.trainable = True
    names = [l.name for l in top.layers]
    first = names.index(CUTS[n_layers])
    for i, l in enumerate(top.layers):
        l.trainable = i >= first and not isinstance(l, tf.keras.layers.BatchNormalization)
    return sum(1 for l in top.layers[first:])


def fit(model, X, y, Xv, yv, lr, batch, epochs, cw, seed):
    model.compile(tf.keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    set_seed(seed)
    h = model.fit(X, y, validation_data=(Xv, yv), epochs=epochs, batch_size=batch,
                  class_weight=cw, callbacks=[es], verbose=0, shuffle=True)
    return len(h.history["loss"])


def evaluate(model, X, y):
    p = model.predict(X, batch_size=128, verbose=0).argmax(1)
    return f1_score(y, p, average="macro"), accuracy_score(y, p), p


# ---------------------------------------------------------------- experiment
def treatments():
    return [(lr, L, b) for lr in LEVELS["lr"] for L in LEVELS["layers"] for b in LEVELS["batch"]]


def run(blocks):
    feats, labels, s, meta = load_work()
    X, y = feats[s["train"]], labels[s["train"]]
    Xv, yv = feats[s["val"]], labels[s["val"]]
    Xt, yt = feats[s["test"]], labels[s["test"]]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(6), y=y)))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if RESULTS.exists():
        for line in open(RESULTS).read().splitlines()[1:]:
            f = line.split(","); done.add((int(f[1]), float(f[3]), int(f[4]), int(f[5])))
    else:
        open(RESULTS, "w").write("run_order,block,treatment,lr,layers,batch,val_macro_f1,val_acc,"
                                 "test_macro_f1,test_acc,epochs,train_seconds\n")
    for r in blocks:
        head_path = WORK / f"head_block{r}.weights.h5"
        model, top = build(meta["weights"], seed=r)
        if not head_path.exists():                       # phase 1: frozen backbone, train head only
            top.trainable = False
            fit(model, X, y, Xv, yv, 1e-3, 32, MAX_EPOCHS_HEAD, cw, seed=r)
            model.save_weights(head_path)
            f1h, acch, _ = evaluate(model, Xv, yv)
            print(f"block {r} head: val macro F1 {f1h:.4f} acc {acch:.4f}", flush=True)
        order = treatments(); rng = random.Random(1000 + r); rng.shuffle(order)
        for k, (lr, L, b) in enumerate(order, 1):
            if (r, lr, L, b) in done: continue
            model, top = build(meta["weights"], seed=r)
            model.load_weights(head_path)
            set_trainable(top, L)                         # phase 2: fine-tune top layers
            t0 = time.time()
            ep = fit(model, X, y, Xv, yv, lr, b, MAX_EPOCHS_FT, cw, seed=100 * r + k)
            secs = time.time() - t0
            f1v, accv, _ = evaluate(model, Xv, yv); f1t, acct, _ = evaluate(model, Xt, yt)
            tid = treatments().index((lr, L, b)) + 1
            with open(RESULTS, "a") as fh:
                fh.write(f"{(r - 1) * len(order) + k},{r},{tid},{lr},{L},{b},{f1v:.4f},{accv:.4f},"
                         f"{f1t:.4f},{acct:.4f},{ep},{secs:.1f}\n")
            print(f"block {r} run {k}/{len(order)} lr={lr} layers={L} batch={b}: val F1 {f1v:.4f} "
                  f"acc {accv:.4f} | {ep} ep {secs:.0f}s", flush=True)


# ---------------------------------------------------------------- final model
def final(lr, L, b, seed=7):
    feats, labels, s, meta = load_work()
    X, y = feats[s["train"]], labels[s["train"]]
    Xv, yv = feats[s["val"]], labels[s["val"]]
    Xt, yt = feats[s["test"]], labels[s["test"]]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(6), y=y)))
    model, top = build(meta["weights"], seed=seed)
    top.trainable = False
    fit(model, X, y, Xv, yv, 1e-3, 32, MAX_EPOCHS_HEAD, cw, seed=seed)
    set_trainable(top, L)
    fit(model, X, y, Xv, yv, lr, b, MAX_EPOCHS_FT, cw, seed=seed + 1)
    f1t, acct, pred = evaluate(model, Xt, yt)
    # assemble the deployable end-to-end model: image (224x224x3, preprocessed) -> 6 probabilities
    base = backbone(meta["weights"])
    lower = tf.keras.Model(base.input, base.get_layer(CUT_IN).input)
    inp = tf.keras.Input((IMG, IMG, 3))
    full = tf.keras.Model(inp, model(lower(inp)), name="trashsort_mobilenetv2")
    out = WORK.parent / "results"
    full.save(out / "trashsort_mobilenetv2.keras")
    np.save(out / "final_test_pred.npy", pred)
    x1 = np.zeros((1, IMG, IMG, 3), np.float32); full(x1)
    t0 = time.time()
    for _ in range(50): full(x1, training=False)
    ms = (time.time() - t0) / 50 * 1000
    size = (out / "trashsort_mobilenetv2.keras").stat().st_size / 1e6
    info = {"lr": lr, "layers": L, "batch": b, "test_macro_f1": f1t, "test_acc": acct,
            "cpu_latency_ms": ms, "model_mb": size, "params": int(full.count_params())}
    json.dump(info, open(out / "final_model.json", "w"), indent=2)
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--data", required=True); p.add_argument("--weights", default="imagenet")
    p.add_argument("--work", default=None)
    p = sp.add_parser("run"); p.add_argument("--blocks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--lrs", type=float, nargs="+", default=None)
    p = sp.add_parser("final"); p.add_argument("--lr", type=float); p.add_argument("--layers", type=int); p.add_argument("--batch", type=int)
    a = ap.parse_args()
    if a.cmd == "prepare": prepare(a.data, None if a.weights == "none" else a.weights)
    elif a.cmd == "run":
        if a.lrs: LEVELS["lr"] = a.lrs
        run(a.blocks)
    else: final(a.lr, a.layers, a.batch)
