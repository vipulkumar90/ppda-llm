"""Aggregate saved test predictions -> metrics JSON/CSV + confusion matrices.

Expects one .npz per run, saved by your training code, containing:
    y_true, y_pred   (1-D int arrays over the TEST set)
Directory layout assumed:  results/<method>/seed<k>/preds.npz
    method in {baseline, stda_*, ppda_*, ...}

Usage:  python make_cm.py --root results --out summary
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score

CLASSES = ["walking","sitting","lying","climbing_down","running","standing","climbing_up","jumping"]  # REALWORLD, alphabetical (check vs your label map!)

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results")
ap.add_argument("--out", default="summary")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

rows, per_method = [], {}
for f in sorted(glob.glob(os.path.join(args.root, "*", "*", "preds.npz"))):
    method, seed = f.split(os.sep)[-3], f.split(os.sep)[-2]
    d = np.load(f)
    yt, yp = d["y_true"], d["y_pred"]
    rows.append(dict(method=method, seed=seed,
                     macro_f1=100 * f1_score(yt, yp, average="macro"),
                     acc=100 * accuracy_score(yt, yp)))
    per_method.setdefault(method, []).append((yt, yp))

df = pd.DataFrame(rows)
df.to_csv(f"{args.out}/per_run_metrics.csv", index=False)
agg = df.groupby("method")[["macro_f1", "acc"]].agg(["mean", "std"]).round(2)
agg.to_csv(f"{args.out}/summary_metrics.csv")
print(agg)

n = len(CLASSES)
for method, runs in per_method.items():
    yt = np.concatenate([r[0] for r in runs]); yp = np.concatenate([r[1] for r in runs])
    cm = confusion_matrix(yt, yp, labels=range(n))
    np.save(f"{args.out}/cm_{method}.npy", cm)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)          # row-normalised
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(CLASSES)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > .5 else "black", fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"REALWORLD – {method} (pooled over {len(runs)} run(s))")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(f"{args.out}/cm_{method}.png", dpi=200); plt.close(fig)
print("saved to", args.out)
