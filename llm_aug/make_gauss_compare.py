"""Paper figure: LLM round-1 truncated Gaussians against the shared N(1, 0.2^2), four activities.

    python llm_aug/make_gauss_compare.py [--out DIR]

Reads llm_aug/round1/params_clamped.json only (no training, no evaluation). Writes gauss_compare.pdf and .png.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, truncnorm

HERE = os.path.dirname(os.path.abspath(__file__))
ACTS = ["walking", "lying", "climbing_up", "standing"]
INK, GREY, BLUE = "#1f2933", "#6b7280", "#2b5d8a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{HERE}/figures")
    ap.add_argument("--wide", action="store_true", help="one row of four panels (two-column width) instead of a 2x2 grid")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    P = json.load(open(f"{HERE}/round1/params_clamped.json"))
    x = np.linspace(0.5, 1.5, 500)
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": GREY, "axes.linewidth": 0.6})
    shape, size = ((1, 4), (7.0, 1.55)) if args.wide else ((2, 2), (3.4, 2.15))
    fig, axes = plt.subplots(*shape, figsize=size, sharex=True, sharey=True, squeeze=False)
    for ax, act in zip(axes.flat, ACTS):
        p = P[act]
        a, b = (p["low"] - p["mu"]) / p["sigma"], (p["high"] - p["mu"]) / p["sigma"]
        t = truncnorm(a, b, loc=p["mu"], scale=p["sigma"])
        ax.plot(x, norm.pdf(x, 1.0, 0.2), color=GREY, ls="--", lw=0.9)
        m = (x >= p["low"]) & (x <= p["high"])
        ax.fill_between(x[m], t.pdf(x[m]), color=BLUE, alpha=0.35, lw=0)
        ax.plot(x[m], t.pdf(x[m]), color=BLUE, lw=1.1)
        ax.set_title(act.replace("_", " "), fontsize=8, color=INK, loc="left", pad=2)
        ax.text(0.02, 0.93, f"SD {t.std():.2f} vs 0.20", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK)
        ax.set_yticks([]); ax.set_xticks([0.5, 1.0, 1.5])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2, width=0.5, labelsize=7)
    top = max(truncnorm((P[a]['low'] - P[a]['mu']) / P[a]['sigma'], (P[a]['high'] - P[a]['mu']) / P[a]['sigma'], loc=P[a]['mu'], scale=P[a]['sigma']).pdf(P[a]['mu']) for a in ACTS)
    axes[0, 0].set_ylim(0, top * (1.45 if not args.wide else 1.3))
    for ax in axes[-1]:
        ax.set_xlabel(r"scaling factor $\alpha$ (unitless)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("density", fontsize=7)
    axes[0, 0].plot([], [], color=BLUE, lw=1.1, label="LLM, round 1 (truncated)")
    axes[0, 0].plot([], [], color=GREY, ls="--", lw=0.9, label=r"shared $\mathcal{N}(1,0.2^2)$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.11 if args.wide else 0.06, 1, 1), h_pad=0.6, w_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/gauss_compare.{ext}", dpi=300)
    print(f"{out}/gauss_compare.pdf")


if __name__ == "__main__":
    main()
