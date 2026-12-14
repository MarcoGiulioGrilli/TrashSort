"""Per-class test metrics and confusion matrix of the final TrashSort model."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
meta = json.load(open(ROOT / "work/meta.json")); labels = np.load(ROOT / "work/labels.npy")
yt = labels[np.array(meta["split"]["test"])]; pred = np.load(ROOT / "results/final_test_pred.npy")
rep = classification_report(yt, pred, target_names=CLASSES, output_dict=True, digits=4)
json.dump(rep, open(ROOT / "results/final_classification_report.json", "w"), indent=2)
print(classification_report(yt, pred, target_names=CLASSES, digits=4))
cm = confusion_matrix(yt, pred)
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
plt.setp(ax.get_xticklabels(), rotation=35, ha="right"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.tight_layout(); fig.savefig(ROOT / "figures/confusion_matrix.png", dpi=200)
