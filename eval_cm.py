"""Evaluate every saved best.pth on the REALWORLD test (default) or validation split -> predictions, metrics, confusion matrices.
Nothing is retrained. Re-run any time; outputs go to --out.

    cd ~/PPDA/runs && mkdir -p _eval && cd _eval          # scratch cwd (models create ./logs dirs)
    python ~/PPDA/eval_cm.py --repo ~/PPDA --runs ~/PPDA/runs --out ~/PPDA/results
    python ~/PPDA/eval_cm.py --repo ~/PPDA --split val          # -> ~/PPDA/results_val (use this for LLM feedback)
"""
import argparse, glob, json, os, pickle, re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=os.path.expanduser("~/PPDA"))
ap.add_argument("--runs", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--split", choices=["test", "val"], default="test", help="recorded split to evaluate")
ap.add_argument("--class_names", default=None, help="comma-separated, in label-index order (optional)")
a = ap.parse_args()
REPO = os.path.abspath(os.path.expanduser(a.repo))
RUNS = os.path.abspath(os.path.expanduser(a.runs or f"{REPO}/runs"))
OUT = os.path.abspath(os.path.expanduser(a.out or f"{REPO}/results" + ("" if a.split == "test" else f"_{a.split}")))
sys.path.insert(0, REPO)
os.makedirs(f"{OUT}/preds", exist_ok=True)

import torch
from torch.utils.data import DataLoader
from simuaug.datasets import SensorDataset
from simuaug.utils import get_default_device
from models import DeepConvLSTM, AttendAndDiscriminate

DATA = f"{REPO}/data/realworld"
W, S = 30, 15
dev = get_default_device()
_cache = {}

def datasets_for(n_sub, comb_idx):
    key = (n_sub, comb_idx)
    if key in _cache: return _cache[key]
    if n_sub is None: prefix = "train"
    else:
        d = pickle.load(open(f"{DATA}/n_sub_combinations_dict.pkl", "rb"))
        prefix = [f"train-{i}" for i in d[n_sub][comb_idx]]
    tr = SensorDataset("realworld", window=W, stride=S, prefix=prefix, path_processed=DATA, lazy_load=True)
    sc = {"mean": tr.mean, "std": tr.std}
    te = SensorDataset("realworld", window=W, stride=S, prefix=a.split, path_processed=DATA, lazy_load=True, **sc)
    _cache[key] = (tr, te); return _cache[key]

rows, pooled = [], {}
for ckpt in sorted(glob.glob(f"{RUNS}/*/w/logs/**/best.pth", recursive=True)):
    tag = os.path.relpath(ckpt, RUNS).split(os.sep)[0]
    if not os.path.exists(f"{RUNS}/{tag}/DONE"):
        print(f"[skip] {tag}: run not finished"); continue
    meta = json.load(open(f"{RUNS}/{tag}/meta.json"))
    seed = int(re.search(r"seed_(\d+)", ckpt).group(1))
    tr, te = datasets_for(meta["n_sub"], meta["comb_idx"])
    if meta["model"] == "DeepConvLSTM":
        m = DeepConvLSTM(n_channels=tr.n_channels, n_classes=tr.n_classes, dataset="realworld", experiment="/eval")
    else:
        m = AttendAndDiscriminate(input_dim=tr.n_channels, num_class=tr.n_classes, dataset="realworld", experiment="/eval")
    m = m.to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model_state_dict"])
    m.eval(); yt, yp = [], []
    with torch.no_grad():
        for x, y, _ in DataLoader(te, batch_size=256, shuffle=False):
            _, logits = m(x.to(dev))
            yp.append(logits.argmax(1).cpu().numpy()); yt.append(y.view(-1).cpu().numpy())
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    np.savez(f"{OUT}/preds/{tag}_seed{seed}.npz", y_true=yt, y_pred=yp)
    rows.append(dict(tag=tag, seed=seed, n_test=len(yt),
                     acc=100*metrics.accuracy_score(yt, yp),
                     f1_macro=100*metrics.f1_score(yt, yp, average="macro"),
                     f1_weighted=100*metrics.f1_score(yt, yp, average="weighted")))
    pooled.setdefault(tag, []).append((yt, yp, tr.n_classes))
    print(f"[ok] {tag} seed {seed}: macro-F1 {rows[-1]['f1_macro']:.2f}")

if not rows: sys.exit("No finished runs found.")
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/per_seed_metrics.csv", index=False)
summ = df.groupby("tag")[["acc", "f1_macro", "f1_weighted"]].agg(lambda s: f"{s.mean():.2f} ± {s.std(ddof=0):.2f}")
summ.to_csv(f"{OUT}/summary_metrics.csv"); print("\n", summ.to_string())

for tag, runs in pooled.items():
    n = runs[0][2]
    names = a.class_names.split(",") if a.class_names else [f"class_{i}" for i in range(n)]
    for seed_i, (yt, yp, _) in enumerate(runs):   # per-seed counts
        np.savetxt(f"{OUT}/cm_{tag}_seed{df[df.tag==tag].seed.iloc[seed_i]}.csv",
                   metrics.confusion_matrix(yt, yp, labels=range(n)), fmt="%d", delimiter=",")
    cm = sum(metrics.confusion_matrix(yt, yp, labels=range(n)) for yt, yp, _ in runs)
    pd.DataFrame(cm, index=names, columns=names).to_csv(f"{OUT}/cm_{tag}_pooled_counts.csv")
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > .5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"REALWORLD – {tag} ({a.split}, row-normalised, {len(runs)} seeds pooled)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(f"{OUT}/cm_{tag}.png", dpi=200); plt.close(fig)
print(f"\nSaved everything to {OUT}")
