"""Draw the report figures from llm_aug/report_data/*.csv (written by make_report_data.py).

    python llm_aug/make_figures.py

Writes llm_aug/figures/fig<N>_<name>.png (300 dpi) and .pdf. Reads only the CSVs: no training, no evaluation.
Colours: fixed categorical reference palette; labels and tables supplement colour.
Grey = no augmentation; light grey = author PPDA reference methods. All arms have three seeds.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr, truncnorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_aug.common import CLASSES, EFFECTIVE_JOINTS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = f"{HERE}/report_data", f"{HERE}/figures"

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
ORDER = ["Baseline", "PPDA MagScale (global)", "LLM round 1", "LLM round 2", "Control A",
         "PPDA MagWarp", "PPDA TimeScale", "PPDA TimeWarp", "PPDA Noise+Bias",
         "Control B", "Sensor placement"]
COLOR = {"Baseline": "#9c9c9c", "PPDA MagScale (global)": BLUE, "LLM round 1": ORANGE,
         "LLM round 2": AQUA, "Control A": YELLOW, "Control B": MAGENTA, "Sensor placement": "#8b6fc0",
         **dict.fromkeys(["PPDA MagWarp", "PPDA TimeScale", "PPDA TimeWarp", "PPDA Noise+Bias"], "#d4d4d4")}
SHORT = {"PPDA MagScale (global)": "Global MagScale", "LLM round 1": "LLM r1", "LLM round 2": "LLM r2",
         "Control A": "Control A", "Baseline": "Baseline", "PPDA MagWarp": "MagWarp",
         "PPDA TimeScale": "TimeScale", "PPDA TimeWarp": "TimeWarp", "PPDA Noise+Bias": "Noise+Bias",
         "Control B": "Control B", "Sensor placement": "Placement + paramix"}
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"{OUT}/{name}.png")


def fig1_macro_f1(m):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    rng = np.random.default_rng(0)
    for ax, split, title in zip(axes, ["val", "test"], ["Validation (2 subjects)", "Test (3 subjects)"]):
        d = m[m.split == split]
        for x, arm in enumerate(ORDER):
            v = d[d.label == arm].f1_macro.values
            ax.bar(x, v.mean(), width=0.7, color=COLOR[arm], edgecolor="white", linewidth=1.5)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color=INK, capsize=3, linewidth=1)
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=INK, zorder=3)
            ax.text(x, v.max() + 0.6, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        g = d[d.label == "PPDA MagScale (global)"].f1_macro.mean()
        ax.axhline(g, color=BLUE, linestyle="--", linewidth=1)
        lo = d.f1_macro.min()
        ax.set_ylim(np.floor(lo / 5) * 5 - 5, d.f1_macro.max() + 4)
        ax.set_xticks(range(len(ORDER)), [SHORT[a] for a in ORDER], rotation=30, ha="right")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Macro F1 (%)")
    fig.text(0.01, -0.14, "Bars = mean, dots = seeds, error bars = sample sd (3 seeds). Placement = rotation + paramix. "
             "Dashed line = global MagScale mean.", fontsize=8, color=INK2)
    save(fig, "fig1_macro_f1")


def fig2_paired_diff(m):
    arms = ["LLM round 1", "LLM round 2", "Control A", "Baseline", "Control B", "Sensor placement"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, split, title in zip(axes, ["val", "test"], ["Validation", "Test"]):
        t = m[m.split == split].pivot_table(index="label", columns="seed", values="f1_macro")
        ax.axvspan(-2, 2, color="#efefef", zorder=0)
        ax.axvline(0, color=INK2, linewidth=1)
        for y, arm in enumerate(arms):
            diff = (t.loc[arm] - t.loc["PPDA MagScale (global)"]).values
            ax.scatter(diff, [y] * 3, s=30, color=COLOR[arm], edgecolor="white", linewidth=1, zorder=3)
            ax.scatter(diff.mean(), y, s=90, marker="D", color=COLOR[arm], edgecolor=INK, linewidth=0.8, zorder=4)
            ax.text(diff.mean(), y + 0.28, f"{diff.mean():+.1f}", ha="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(arms)), arms)
        ax.set_ylim(-0.6, len(arms) - 0.3)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Δ macro F1 vs global MagScale (points)")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.1, "Dots = seed-matched differences (seeds 1-3), diamond = mean. "
             "Grey band = pre-set ±2-point no-difference band.", fontsize=8, color=INK2)
    save(fig, "fig2_paired_diff")


def fig3_per_class(pc):
    acts = ["walking", "climbing_down", "climbing_up", "standing", "sitting", "running", "lying", "jumping"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, split, title in zip(axes, ["val", "test"], ["Validation", "Test"]):
        h = pc[pc.split == split].pivot_table(index="activity", columns="label", values="f1_mean").loc[acts, ORDER]
        im = ax.imshow(h.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(ORDER)), [SHORT[a].replace("\n", " ") for a in ORDER], rotation=35, ha="right")
        ax.set_yticks(range(len(acts)), acts)
        ax.tick_params(axis="y", labelleft=ax is axes[0])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="F1 (mean over seeds)")
    save(fig, "fig3_per_class_f1")


def fig4_walking(c):
    segs = [("walking", "correct (walking)", BLUE), ("climbing_down", "climbing_down", ORANGE),
            ("climbing_up", "climbing_up", AQUA), ("running", "running", YELLOW),
            ("standing", "standing", MAGENTA), ("other", "other", "#9c9c9c")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, split, title in zip(axes, ["val", "test"], ["Validation", "Test"]):
        d = c[(c.split == split) & (c.true == "walking")].copy()
        d["pred"] = d.pred.where(d.pred.isin([s[0] for s in segs]), "other")
        t = d.groupby(["label", "pred"]).share.sum().unstack(fill_value=0).reindex(ORDER)
        left = np.zeros(len(ORDER))
        for key, name, col in segs:
            v = t.get(key, pd.Series(0, index=t.index)).values
            ax.barh(range(len(ORDER)), v, left=left, color=col, edgecolor="white", linewidth=1.5, label=name, height=0.7)
            if key == "walking":
                for y, val in enumerate(v):
                    ax.text(val / 2, y, f"{val:.2f}", ha="center", va="center", fontsize=8, color="white")
            left += v
        ax.set_yticks(range(len(ORDER)), [SHORT[a].replace("\n", " ") for a in ORDER])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of walking windows")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.05, -0.15), ncol=6, fontsize=8)
    save(fig, "fig4_walking_predictions")


def trunc_pdf(x, r):
    if np.isnan(r.low):
        return np.exp(-0.5 * ((x - r.mu) / r.sigma) ** 2) / (r.sigma * np.sqrt(2 * np.pi))
    a, b = (r.low - r.mu) / r.sigma, (r.high - r.mu) / r.sigma
    return truncnorm.pdf(x, a, b, loc=r.mu, scale=r.sigma)


POLICY_COLOR = {"PPDA MagScale (global)": BLUE, "LLM round 2": AQUA, "Control A": YELLOW, "Control B": MAGENTA, "LLM round 1": ORANGE}
# round 1 is drawn last and dashed: where it equals round 2 (5 of 8 activities) both stay visible
POLICY_STYLE = {"LLM round 1": (0, (3, 2))}


def fig5_alpha(p):
    x = np.linspace(0.4, 1.6, 600)
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharex=True, sharey=True)
    for ax, act in zip(axes.flat, CLASSES):
        for pol, col in POLICY_COLOR.items():
            r = p[(p.policy == pol) & (p.activity == act)].iloc[0]
            ax.plot(x, trunc_pdf(x, r), color=col, linewidth=2, label=pol, linestyle=POLICY_STYLE.get(pol, "-"))
        ax.axvline(1, color=INK2, linestyle=":", linewidth=1)
        ax.set_title(act, fontsize=10, color=INK, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("scaling factor α")
    for ax in axes[:, 0]:
        ax.set_ylabel("density")
    axes[1, 1].legend(loc="upper center", bbox_to_anchor=(1.1, -0.28), ncol=4)
    save(fig, "fig5_alpha_distributions")


def fig6_strength(p):
    pols = ["LLM round 1", "LLM round 2", "Control A"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.26
    for k, pol in enumerate(pols):
        v = p[p.policy == pol].set_index("activity").loc[CLASSES, "eff_std"].values
        ax.bar(np.arange(len(CLASSES)) + (k - 1) * w, v, width=w, color=POLICY_COLOR[pol],
               edgecolor="white", linewidth=1.5, label=pol)
    ax.axhline(0.2, color=BLUE, linestyle="--", linewidth=1.5)
    ax.text(len(CLASSES) - 0.5, 0.203, "global MagScale σ = 0.2", ha="right", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=20, ha="right")
    ax.set_ylabel("effective sd of α")
    ax.set_ylim(0, 0.23)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    save(fig, "fig6_effective_strength")


def fig7_val_test(m):
    t = m.pivot_table(index=["label", "seed"], columns="split", values="f1_macro").reset_index()
    rho, pval = spearmanr(t.val, t.test)
    marker = {1: "o", 2: "s", 3: "^"}
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for arm in ORDER:
        d = t[t.label == arm]
        for _, r in d.iterrows():
            ax.scatter(r.val, r.test, s=55, marker=marker[int(r.seed)], color=COLOR[arm],
                       edgecolor=INK if arm.startswith("PPDA ") and arm != "PPDA MagScale (global)" else "white", linewidth=0.8, zorder=3)
        ax.scatter([], [], s=55, color=COLOR[arm], edgecolor=INK if arm.startswith("PPDA ") and arm != "PPDA MagScale (global)" else "white",
                   label=SHORT[arm].replace("\n", " "))
    for s, mk in marker.items():
        ax.scatter([], [], s=40, marker=mk, color="white", edgecolor=INK, label=f"seed {s}")
    ax.set_xlabel("Validation macro F1 (%)")
    ax.set_ylabel("Test macro F1 (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8,
              title=f"Spearman ρ = {rho:.2f} (p = {pval:.2f}, n = {len(t)})", title_fontsize=8)
    save(fig, "fig7_val_vs_test")


def fig8_posture(pos):
    h = pos.pivot_table(index="activity", columns="joint", values="median_angle_deg").loc[CLASSES, EFFECTIVE_JOINTS]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    im = ax.imshow(h.values, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.values[i, j]
            ax.text(j, i, f"{v:.0f}°", ha="center", va="center", fontsize=8, color="white" if v > 55 else INK)
    ax.set_xticks(range(len(EFFECTIVE_JOINTS)), EFFECTIVE_JOINTS, rotation=20, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, label="median joint angle (deg)")
    fig.text(0.01, -0.09, "Relative to the fitted body model's rest pose, not anatomical neutral. "
             "Training subjects only.", fontsize=8, color=INK2)
    save(fig, "fig8_posture")


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(f"{DATA}/macro_f1_per_seed.csv")
    pc = pd.read_csv(f"{DATA}/per_class_f1.csv")
    c = pd.read_csv(f"{DATA}/confusion_pooled.csv")
    p = pd.read_csv(f"{DATA}/aug_params.csv")
    pos = pd.read_csv(f"{DATA}/posture_deg.csv")
    assert set(ORDER) == set(m.label), f"arms in data {sorted(set(m.label))} != ORDER"
    fig1_macro_f1(m); fig2_paired_diff(m); fig3_per_class(pc); fig4_walking(c)
    fig5_alpha(p); fig6_strength(p); fig7_val_test(m); fig8_posture(pos)


if __name__ == "__main__":
    main()
