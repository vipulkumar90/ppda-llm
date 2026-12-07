"""Step 2: build the LLM prompt that asks for activity-specific MagnitudeScaling parameters.

Combines (all leakage-safe):
  - llm_aug/motion_stats.json                       training-subject motion statistics (Step 1)
  - results_val/cm_<tag>_pooled_counts.csv          VALIDATION confusion matrix of the current policy
  - for round >= 2: the previous round's params_clamped.json and its validation results
  - results_val/preds/*.npz                         VALIDATION results of the 30-epoch reference arms (baseline and
                                                    the author's individual PPDA scripts) and of earlier LLM rounds
Never reads results/ (test split).

    python llm_aug/build_prompt.py --round 1
    python llm_aug/build_prompt.py --round 2 --feedback_tag DeepConvLSTM_ppda_magscale_llm_r1_e30

Output: llm_aug/round<N>/prompt.md. Paste it into Claude, save the whole reply as llm_aug/round<N>/response.md,
then run llm_aug/validate_params.py --round <N>.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_aug.common import CLASSES, EFFECTIVE_JOINTS, REPO

HERE = os.path.dirname(os.path.abspath(__file__))
GLOBAL_TAG = "DeepConvLSTM_ppda_magscale_e30_s1"

# Hard limits that validate_params.py enforces. Derived from paper Table III (sigma in {0.1, 0.2, 0.4, 0.6},
# mu = 1); the mu/low/high guards are our own conservative choices, not from the paper.
LIMITS = dict(mu=(0.8, 1.2), sigma=(0.0, 0.6), low_min=0.5, high_max=1.5)


def class_report(tag):
    """Per-class precision/recall/F1 and main confusions from a validation pooled-count CSV."""
    path = f"{REPO}/results_val/cm_{tag}_pooled_counts.csv"
    cm = pd.read_csv(path, index_col=0)
    assert list(cm.index) == CLASSES, f"{path}: class order {list(cm.index)} != {CLASSES}"
    c = cm.values.astype(float); tp = np.diag(c)
    prec, rec = tp / c.sum(0).clip(min=1), tp / c.sum(1).clip(min=1)
    f1 = 2 * prec * rec / (prec + rec).clip(min=1e-9)
    rown = c / c.sum(1, keepdims=True)
    lines = ["| activity | precision | recall | F1 | most often confused with (share of its windows) |",
             "|---|---|---|---|---|"]
    for i, n in enumerate(CLASSES):
        conf = [(rown[i, j], CLASSES[j]) for j in np.argsort(-rown[i]) if j != i and rown[i, j] >= 0.02][:3]
        conf_s = ", ".join(f"{name} ({v:.2f})" for v, name in conf) or "-"
        lines.append(f"| {n} | {prec[i]:.2f} | {rec[i]:.2f} | {f1[i]:.2f} | {conf_s} |")
    return "\n".join(lines), float(f1.mean())


# 30-epoch reference arms, all trained with the author's scripts via run_all.sh (same protocol as the LLM arms).
# Keys are run-tag stems; the 100-epoch "DeepConvLSTM_baseline" is deliberately excluded.
REFERENCE_ARMS = {
    "baseline, no augmentation": "baseline_e30",
    "PPDA magnitude scaling, global sigma 0.2": "ppda_magscale_e30",
    "PPDA magnitude warping, sigma 0.2, 4 knots": "ppda_magwarp_e30",
    "PPDA time scaling, factor in [0.8, 1.2]": "ppda_timescale_e30",
    "PPDA time warping, sigma 0.1, 4 knots": "ppda_timewarp_e30",
    "PPDA sensor noise + bias, sigma 0.2": "ppda_noisebias_e30",
}


def arms_table(round_):
    """Validation macro F1 (seed 1 and mean over seeds) and per-class F1 for every reference arm and earlier LLM round."""
    from sklearn.metrics import f1_score
    arms = dict(REFERENCE_ARMS)
    arms.update({f"LLM round {r}, activity-specific magnitude scaling": f"ppda_magscale_llm_r{r}_e30" for r in range(1, round_)})
    lines = ["| augmentation | seeds | macro F1 seed 1 | macro F1 mean | " + " | ".join(CLASSES) + " |",
             "|---|---|---|---|" + "---|" * len(CLASSES)]
    for name, stem in arms.items():
        files = sorted(glob.glob(f"{REPO}/results_val/preds/DeepConvLSTM_{stem}_*seed*.npz"))
        if not files:
            sys.exit(f"no validation predictions for {stem}: run eval_cm.py --split val first")
        seeds, macro, per_class = [], [], []
        for f in files:
            z = np.load(f)
            seeds.append(int(f.rsplit("seed", 1)[1].split(".")[0]))
            macro.append(100 * f1_score(z["y_true"], z["y_pred"], average="macro"))
            per_class.append(f1_score(z["y_true"], z["y_pred"], average=None, labels=range(len(CLASSES))))
        s1 = f"{macro[seeds.index(1)]:.2f}" if 1 in seeds else "-"
        pc = " | ".join(f"{v:.2f}" for v in np.mean(per_class, axis=0))
        lines.append(f"| {name} | {','.join(map(str, sorted(seeds)))} | {s1} | {np.mean(macro):.2f} | {pc} |")
    return "\n".join(lines)


def posture_table():
    acts = json.load(open(f"{HERE}/motion_stats.json"))["activities"]
    lines = ["| activity | " + " | ".join(EFFECTIVE_JOINTS) + " |", "|---|" + "---|" * len(EFFECTIVE_JOINTS)]
    for n in CLASSES:
        lines.append(f"| {n} | " + " | ".join(str(acts[n]["median_angle_deg"][j]) for j in EFFECTIVE_JOINTS) + " |")
    return "\n".join(lines)


def motion_table():
    acts = json.load(open(f"{HERE}/motion_stats.json"))["activities"]
    lines = ["| activity | sensor speed median deg/s | sensor speed p90 deg/s | effective-joint amplitude deg "
             "| amplitude CV across recordings | recordings | minutes of data |", "|---|---|---|---|---|---|---|"]
    for n in CLASSES:
        v = acts[n]
        lines.append(f"| {n} | {v['seg_speed_med_dps']} | {v['seg_speed_p90_dps']} | {v['amplitude_deg']} | "
                     f"{v['amplitude_cv']} | {v['n_recordings']} | {v['duration_s'] / 60:.0f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--feedback_tag", default=GLOBAL_TAG,
                    help="run tag whose VALIDATION confusion matrix is shown (results_val/)")
    a = ap.parse_args()
    out_dir = f"{HERE}/round{a.round}"; os.makedirs(out_dir, exist_ok=True)

    report, macro_f1 = class_report(a.feedback_tag)
    prev = ""
    if a.round > 1:
        p = json.load(open(f"{HERE}/round{a.round - 1}/params_clamped.json"))
        prev = ("\n## Previous round\nThe validation results above come from training with these parameters "
                "(round " + str(a.round - 1) + "). Refine them; change only what the evidence supports.\n\n```json\n"
                + json.dumps(p, indent=1) + "\n```\n")
        current = "the previous round's activity-specific parameters (below)"
    else:
        current = "one global setting for all activities: mu = 1.0, sigma = 0.2, no bounds"

    prompt = f"""# Task: choose activity-specific augmentation parameters for a human activity recognition model

You are helping tune a physics-based data augmentation for wearable-sensor activity recognition. Reply with
a short reasoning section and then ONE JSON code block in the exact format given at the end.

## Setup
- Dataset: REALWORLD. 8 activities, label index order: {", ".join(f"{i}={n}" for i, n in enumerate(CLASSES))}.
- 7 body-worn IMUs (accelerometer + gyroscope): head, waist, chest, left upper arm, left forearm, left thigh, left shin.
- Classifier: DeepConvLSTM on 1-second windows. Validation = 2 unseen subjects. Test = 3 other unseen subjects.
- Augmentation: a biomechanical simulator (WIMUSim) replays each recorded movement, fitted as a sequence of
  joint rotations, and synthesises new IMU signals. "MagnitudeScaling" multiplies the rotation angle of 9 joints
  (pelvis, both shoulders, elbows, hips, knees) by a factor alpha. One alpha is drawn per window and shared by
  all 9 joints. Only 5 of them can change a sensor signal: pelvis (moves the torso, head and left-arm sensors),
  left shoulder, left elbow, left hip, left knee. The right arm and leg carry no sensor. alpha > 1 = larger joint rotations, alpha < 1 = smaller. The scaling is applied to the WHOLE
  joint angle (posture included), not only to the swing around the mean. The label is kept unchanged.
  It is applied to 50% of training batches; the rest use unmodified simulated data.
- Currently: {current}.
- New option: per activity, alpha ~ Normal(mu, sigma) truncated to [low, high].

## Evidence 1: motion statistics per activity (training subjects only)
{motion_table()}

How to read it: "sensor speed" = how fast the body segments carrying sensors rotate (world frame). Still
activities sit at about 45 deg/s, which is the fitting-noise floor of the motion data, not real movement.
"Effective-joint amplitude" = std over time of the 5 effective joints' rotation angle; it barely separates
activities because fitting noise inflates it, so give it little weight. "Amplitude CV" = how much amplitude
differs between recordings (people), a hint of natural between-person variability.

## Evidence 2: validation results of the current policy (run: {a.feedback_tag}, macro F1 {macro_f1:.3f})
{report}

Caveats: the validation subjects are easier than the test subjects (every model scores 15-25 points
higher on validation). Classes at F1 >= 0.95 leave little room to improve; the main room is walking and the two
stair classes. Results vary by roughly +/-1 point between training seeds.

## Evidence 3: all augmentations under the same protocol (validation, 30 epochs, per-class F1 = mean over seeds)
{arms_table(a.round)}

Most single augmentations have only seed 1, so compare them with the "macro F1 seed 1" column (same seed,
like for like); the mean column is over the listed seeds. Seed-to-seed spread is roughly +/-1 point on validation.

## Evidence 1b: posture - median joint rotation angle in degrees (training subjects only)
{posture_table()}

Each value is the joint's rotation relative to its parent segment in the fitted body model, median over time and
then over recordings. Because the WHOLE angle is scaled, alpha changes a joint by about (alpha - 1) x angle:
e.g. alpha = 1.2 adds about 18 deg to a 90 deg joint but about 1 deg to a 5 deg joint. These are approximate:
the body model was fitted from 7 sensors, and the fit can split a rotation between a joint and its parent.
0 deg is the body model's rest pose, not an anatomical neutral, and some values are not anatomical (e.g. median
knee angle while walking); compare activities with each other rather than reading values as clinical angles.
{prev}
## Constraints (values outside are clipped automatically)
- mu in [{LIMITS['mu'][0]}, {LIMITS['mu'][1]}]; sigma in [{LIMITS['sigma'][0]}, {LIMITS['sigma'][1]}] (the original paper used sigma in {{0.1, 0.2, 0.4, 0.6}}).
- {LIMITS['low_min']} <= low <= mu <= high <= {LIMITS['high_max']}.
- sigma = 0 means a fixed factor alpha = mu (use mu = 1, sigma = 0 to switch the augmentation off for an activity).
- Keep the activity physically plausible: scaled movement must still look like the same activity
  (e.g. walking scaled too far may resemble stair climbing or running).

## Required output format
Exactly one ```json block with all 8 activities, keys spelled exactly as below:
```json
{{
  "walking":       {{"mu": 1.0, "sigma": 0.2, "low": 0.7, "high": 1.3, "why": "one short sentence"}},
  "sitting":       {{"mu": 1.0, "sigma": 0.2, "low": 0.7, "high": 1.3, "why": "..."}},
  "lying":         {{"...": "..."}},
  "climbing_down": {{"...": "..."}},
  "running":       {{"...": "..."}},
  "standing":      {{"...": "..."}},
  "climbing_up":   {{"...": "..."}},
  "jumping":       {{"...": "..."}}
}}
```
"""
    open(f"{out_dir}/prompt.md", "w").write(prompt)
    print(f"wrote {out_dir}/prompt.md ({len(prompt.split())} words); feedback macro F1 {macro_f1:.3f}")


if __name__ == "__main__":
    main()
