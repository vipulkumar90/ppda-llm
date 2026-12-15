"""Collect every result of the LLM-augmentation study into tidy CSVs for plotting (see docs/llm_aug/LLM_AUG_REPORT.md).

    python llm_aug/make_report_data.py

Reads (no training, no evaluation):
  results_val/preds/*.npz, results/preds/*.npz   predictions written by eval_cm.py (validation / test split)
  llm_aug/round{1,2}/params_clamped.json, llm_aug/controls/{A_strength_matched,B_permuted_r1}.json
  llm_aug/motion_stats.json
Writes llm_aug/report_data/:
  macro_f1_per_seed.csv   arm, label, split, seed, f1_macro
  per_class_f1.csv        arm, label, split, activity, f1_mean, f1_std, n_seeds
  confusion_pooled.csv    arm, label, split, true, pred, share   (row-normalised, seeds pooled)
  aug_params.csv          policy, activity, mu, sigma, low, high, eff_mean, eff_std
  posture_deg.csv         activity, joint, median_angle_deg
Only 30-epoch runs are included; the 100-epoch "DeepConvLSTM_baseline" is excluded on purpose.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import truncnorm
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_aug.common import CLASSES, REPO

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/report_data"

# run-tag stem -> short plot label
ARMS = {
    "baseline_e30": "Baseline",
    "ppda_magscale_e30": "PPDA MagScale (global)",
    "ppda_magwarp_e30": "PPDA MagWarp",
    "ppda_timescale_e30": "PPDA TimeScale",
    "ppda_timewarp_e30": "PPDA TimeWarp",
    "ppda_noisebias_e30": "PPDA Noise+Bias",
    "ppda_magscale_llm_r1_e30": "LLM round 1",
    "ppda_magscale_llm_r2_e30": "LLM round 2",
    "ppda_magscale_ctrlA_e30": "Control A",
    "ppda_magscale_ctrlB_e30": "Control B",
    "ppda_rotation_e30": "Sensor placement",
}
POLICIES = {"LLM round 1": "round1/params_clamped.json", "LLM round 2": "round2/params_clamped.json",
            "Control A": "controls/A_strength_matched.json", "Control B": "controls/B_permuted_r1.json"}


def main():
    os.makedirs(OUT, exist_ok=True)
    macro, per_class, conf = [], [], []
    for split, d in [("val", "results_val"), ("test", "results")]:
        for stem, label in ARMS.items():
            files = sorted(glob.glob(f"{REPO}/{d}/preds/DeepConvLSTM_{stem}_*seed*.npz"))
            # Exclude the failed earlier rotation run; every arm now has seeds 1–3.
            if stem == "ppda_rotation_e30":
                files = [f for f in files if "_s1-2-3_seed" in f]
            seeds = [int(f.rsplit("seed", 1)[1].split(".")[0]) for f in files]
            assert sorted(seeds) == [1, 2, 3], f"missing/duplicate predictions: {d} {stem}: {seeds}"
            f1s, cm = [], 0
            for f in files:
                z = np.load(f)
                seed = int(f.rsplit("seed", 1)[1].split(".")[0])
                macro.append(dict(arm=stem, label=label, split=split, seed=seed,
                                  f1_macro=100 * f1_score(z["y_true"], z["y_pred"], average="macro")))
                f1s.append(f1_score(z["y_true"], z["y_pred"], average=None, labels=range(len(CLASSES))))
                cm = cm + confusion_matrix(z["y_true"], z["y_pred"], labels=range(len(CLASSES)))
            f1s = np.array(f1s)
            for i, a in enumerate(CLASSES):
                per_class.append(dict(arm=stem, label=label, split=split, activity=a, f1_mean=f1s[:, i].mean(),
                                      f1_std=f1s[:, i].std(ddof=1) if len(f1s) > 1 else np.nan, n_seeds=len(f1s)))
            share = cm / cm.sum(1, keepdims=True)
            conf += [dict(arm=stem, label=label, split=split, true=CLASSES[i], pred=CLASSES[j], share=share[i, j])
                     for i in range(len(CLASSES)) for j in range(len(CLASSES))]
    pd.DataFrame(macro).round(3).to_csv(f"{OUT}/macro_f1_per_seed.csv", index=False)
    pd.DataFrame(per_class).round(4).to_csv(f"{OUT}/per_class_f1.csv", index=False)
    pd.DataFrame(conf).round(4).to_csv(f"{OUT}/confusion_pooled.csv", index=False)

    rows = [dict(policy="PPDA MagScale (global)", activity=a, mu=1.0, sigma=0.2, low=np.nan, high=np.nan,
                 eff_mean=1.0, eff_std=0.2) for a in CLASSES]
    for name, path in POLICIES.items():
        for a, v in json.load(open(f"{HERE}/{path}")).items():
            t = truncnorm((v["low"] - v["mu"]) / v["sigma"], (v["high"] - v["mu"]) / v["sigma"],
                          loc=v["mu"], scale=v["sigma"])
            rows.append(dict(policy=name, activity=a, mu=v["mu"], sigma=v["sigma"], low=v["low"], high=v["high"],
                             eff_mean=t.mean(), eff_std=t.std()))
    pd.DataFrame(rows).round(4).to_csv(f"{OUT}/aug_params.csv", index=False)

    acts = json.load(open(f"{HERE}/motion_stats.json"))["activities"]
    pd.DataFrame([dict(activity=a, joint=j, median_angle_deg=v) for a in CLASSES
                  for j, v in acts[a]["median_angle_deg"].items()]).to_csv(f"{OUT}/posture_deg.csv", index=False)

    m = pd.DataFrame(macro)
    print(m.groupby(["split", "label"]).f1_macro.agg(["mean", "std", "count"]).round(2).to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
