"""End-to-end check of the deployed service: sends every test image to the running API
and measures accuracy, the effect of the confidence threshold (FR4) and latency (NFR2).
Usage: python eval/evaluate_deployed.py --url http://localhost:8000 --split split.json
(split.json: [{"path": ".../plastic480.jpg", "label": "plastic"}, ...])"""
import argparse, json, time
from pathlib import Path
import httpx
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--split", required=True, help="JSON with a list of {path, label}")
ap.add_argument("--out", default="eval/results.json")
a = ap.parse_args()
items = json.load(open(a.split))
rows = []
with httpx.Client(timeout=30) as c:
    for it in items:
        data = Path(it["path"]).read_bytes()
        t0 = time.perf_counter()
        r = c.post(f"{a.url}/api/predict", files={"image": ("x.jpg", data, "image/jpeg")})
        e2e = (time.perf_counter() - t0) * 1000
        d = r.json()
        rows.append({"label": it["label"], "pred": d["predicted_class"], "conf": d["confidence"],
                     "unsure": d["unsure"], "alts": [x["class"] for x in d["alternatives"]], "inference_ms": d["inference_ms"], "e2e_ms": e2e, "status": r.status_code})
y = np.array([r["label"] for r in rows]); p = np.array([r["pred"] for r in rows]); u = np.array([r["unsure"] for r in rows])
inf = np.array([r["inference_ms"] for r in rows]); e2e = np.array([r["e2e_ms"] for r in rows])
classes = sorted(set(y))
f1 = np.mean([2 * ((p == c) & (y == c)).sum() / max(((p == c).sum() + (y == c).sum()), 1) for c in classes])
res = {"n": len(rows), "all_200": all(r["status"] == 200 for r in rows),
       "accuracy": float((y == p).mean()), "macro_f1": float(f1),
       "unsure_share": float(u.mean()), "accuracy_when_confident": float((y[~u] == p[~u]).mean()),
       "accuracy_when_unsure": float((y[u] == p[u]).mean()),
       "true_class_in_top2_when_unsure": float(np.mean([r["label"] in r["alts"] for r in rows if r["unsure"]])),
       "inference_ms_p50": float(np.percentile(inf, 50)), "inference_ms_p95": float(np.percentile(inf, 95)),
       "e2e_ms_p50": float(np.percentile(e2e, 50)), "e2e_ms_p95": float(np.percentile(e2e, 95)), "e2e_ms_max": float(e2e.max())}
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps(res, indent=2))
