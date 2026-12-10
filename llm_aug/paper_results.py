"""Print every number used in the paper's Results section and draw its two one-column figures.

    /mnt/d/Project/PPDA/ppda-env/bin/python llm_aug/paper_results.py [--out DIR]

Reads only llm_aug/report_data/*.csv (written by make_report_data.py): no training, no evaluation.
Figures go to DIR (default: the paper repo's figures/ folder) as PDF.
Compare the printed numbers with 04_results.tex to check the paper.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = f"{HERE}/report_data"
PAPER_FIGS = os.path.normpath(f"{HERE}/../../20261214_vipul_softkyushu/figures")

# paper names for the five three-seed configurations, in table order
NAMES = {"Baseline": "No augmentation", "PPDA MagScale (global)": "Shared",
         "LLM round 1": "LLM round 1", "LLM round 2": "LLM round 2", "Control A": "Control A"}
ARMS = list(NAMES)
COMPARISONS = [("PPDA MagScale (global)", "Baseline"), ("LLM round 1", "PPDA MagScale (global)"),
               ("LLM round 2", "PPDA MagScale (global)"), ("Control A", "PPDA MagScale (global)"),
               ("LLM round 1", "Control A")]

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
WIDTH = 3.3  # inches, one 85 mm column


def print_numbers(m, pc, c):
    t = m.pivot_table(index=["label", "split"], columns="seed", values="f1_macro")
    print("== Table: macro F1 (%), mean ± sample SD over seeds 1-3 ==")
    for a in ARMS:
        cells = [f"{t.loc[(a, s)].mean():.1f} ± {t.loc[(a, s)].std(ddof=1):.1f}" for s in ["val", "test"]]
        print(f"{NAMES[a]:16s} val {cells[0]:12s} test {cells[1]}")
    print("\n== Seed-matched differences (points): mean [seed 1, 2, 3] ==")
    for a, b in COMPARISONS:
        for s in ["val", "test"]:
            d = (t.loc[(a, s)] - t.loc[(b, s)]).values
            print(f"{NAMES[a]} - {NAMES[b]:16s} {s:4s} {d.mean():+.2f} [{', '.join(f'{x:+.2f}' for x in d)}]")
    print("\n== Validation minus test macro F1 (mean over seeds) ==")
    for a in ARMS:
        print(f"{NAMES[a]:16s} {t.loc[(a, 'val')].mean() - t.loc[(a, 'test')].mean():.1f}")
    print("\n== Test per-class F1 (mean over seeds) ==")
    p = pc[pc.split == "test"].pivot_table(index="activity", columns="label", values="f1_mean")[ARMS]
    print(p.rename(columns=NAMES).round(2).to_string())
    print("\n== Walking windows: share predicted as each group (%, pooled over seeds) ==")
    print(walking_groups(c).round(1).to_string())


def walking_groups(c):
    d = c[(c.true == "walking") & c.label.isin(ARMS)].copy()
    group = {"walking": "walking", "running": "running", "climbing_up": "stairs", "climbing_down": "stairs"}
    d["group"] = d.pred.map(group).fillna("other")
    g = d.groupby(["label", "split", "group"]).share.sum().unstack(fill_value=0) * 100
    return g[["walking", "stairs", "running", "other"]].reindex(
        pd.MultiIndex.from_product([ARMS, ["val", "test"]], names=["label", "split"]))


def fig_paired(m, out):
    t = m.pivot_table(index=["label", "split"], columns="seed", values="f1_macro")
    fig, ax = plt.subplots(figsize=(WIDTH, 1.8))
    ax.axvspan(-2, 2, color="#efefef", zorder=0)
    ax.axvline(0, color=INK2, linewidth=0.8)
    for y, (a, b) in enumerate(COMPARISONS):
        for s, dy, col in [("val", -0.17, GREY), ("test", 0.17, BLUE)]:
            d = (t.loc[(a, s)] - t.loc[(b, s)]).values
            ax.scatter(d, [y + dy] * 3, s=12, color=col, edgecolor="white", linewidth=0.5, zorder=3)
            ax.scatter(d.mean(), y + dy, s=30, marker="D", color=col, edgecolor=INK, linewidth=0.6, zorder=4,
                       label={"val": "Validation", "test": "Test"}[s] if y == 0 else None)
    ax.set_yticks(range(len(COMPARISONS)), [f"{NAMES[a]} − {NAMES[b]}" for a, b in COMPARISONS])
    ax.invert_yaxis()
    ax.set_xlabel("Difference in macro F1 (points)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7, handletextpad=0.2)
    fig.savefig(f"{out}/paired_diff.pdf")


def fig_walking(c, out):
    g = walking_groups(c)  # percent of true walking windows
    colors = {"walking": BLUE, "stairs": ORANGE, "running": "#f2a600", "other": GREY}
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 2.1), sharex=True)
    for ax, s, title in zip(axes, ["val", "test"], ["Validation subjects", "Test subjects"]):
        left = np.zeros(len(ARMS))
        for k, col in colors.items():
            v = g.xs(s, level="split").loc[ARMS, k].values
            ax.barh(range(len(ARMS)), v, left=left, color=col, edgecolor="white", linewidth=0.8, height=0.7,
                    label=k if s == "val" else None)
            if k in ("walking", "running"):
                for y, (l, x) in enumerate(zip(left, v)):
                    if x >= 8:
                        ax.text(l + x / 2, y, f"{x:.0f}", ha="center", va="center", fontsize=7,
                                color="white" if k == "walking" else INK)
            left += v
        ax.set_yticks(range(len(ARMS)), [NAMES[a] for a in ARMS])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=8, color=INK, loc="left", pad=2)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("Share of true walking windows (%)")
    fig.legend(loc="lower center", bbox_to_anchor=(0.55, 0.02), ncol=4, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/walking_predictions.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=PAPER_FIGS)
    out = ap.parse_args().out
    m = pd.read_csv(f"{DATA}/macro_f1_per_seed.csv")
    pc = pd.read_csv(f"{DATA}/per_class_f1.csv")
    c = pd.read_csv(f"{DATA}/confusion_pooled.csv")
    assert set(ARMS) <= set(m.label) and (m[m.label.isin(ARMS)].groupby(["label", "split"]).size() == 3).all()
    print_numbers(m, pc, c)
    os.makedirs(out, exist_ok=True)
    fig_paired(m, out)
    fig_walking(c, out)
    print(f"\nFigures written to {out}")
