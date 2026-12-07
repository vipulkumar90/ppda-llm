# Task: choose activity-specific augmentation parameters for a human activity recognition model

You are helping tune a physics-based data augmentation for wearable-sensor activity recognition. Reply with
a short reasoning section and then ONE JSON code block in the exact format given at the end.

## Setup
- Dataset: REALWORLD. 8 activities, label index order: 0=walking, 1=sitting, 2=lying, 3=climbing_down, 4=running, 5=standing, 6=climbing_up, 7=jumping.
- 7 body-worn IMUs (accelerometer + gyroscope): head, waist, chest, left upper arm, left forearm, left thigh, left shin.
- Classifier: DeepConvLSTM on 1-second windows. Validation = 2 unseen subjects. Test = 3 other unseen subjects.
- Augmentation: a biomechanical simulator (WIMUSim) replays each recorded movement, fitted as a sequence of
  joint rotations, and synthesises new IMU signals. "MagnitudeScaling" multiplies the rotation angle of 9 joints
  (pelvis, both shoulders, elbows, hips, knees) by a factor alpha. One alpha is drawn per window and shared by
  all 9 joints. Only 5 of them can change a sensor signal: pelvis (moves the torso, head and left-arm sensors),
  left shoulder, left elbow, left hip, left knee. The right arm and leg carry no sensor. alpha > 1 = larger joint rotations, alpha < 1 = smaller. The scaling is applied to the WHOLE
  joint angle (posture included), not only to the swing around the mean. The label is kept unchanged.
  It is applied to 50% of training batches; the rest use unmodified simulated data.
- Currently: the previous round's activity-specific parameters (below).
- New option: per activity, alpha ~ Normal(mu, sigma) truncated to [low, high].

## Evidence 1: motion statistics per activity (training subjects only)
| activity | sensor speed median deg/s | sensor speed p90 deg/s | effective-joint amplitude deg | amplitude CV across recordings | recordings | minutes of data |
|---|---|---|---|---|---|---|
| walking | 142.6 | 260.6 | 8.49 | 0.258 | 10 | 106 |
| sitting | 46.7 | 101.8 | 9.3 | 0.476 | 10 | 105 |
| lying | 43.8 | 94.1 | 10.06 | 0.394 | 10 | 105 |
| climbing_down | 163.2 | 307.9 | 11.88 | 0.173 | 12 | 84 |
| running | 256.5 | 471.3 | 10.47 | 0.231 | 18 | 91 |
| standing | 43.1 | 92.2 | 7.33 | 0.621 | 11 | 100 |
| climbing_up | 164.8 | 314.6 | 13.92 | 0.146 | 12 | 95 |
| jumping | 228.5 | 450.7 | 8.89 | 0.265 | 10 | 16 |

How to read it: "sensor speed" = how fast the body segments carrying sensors rotate (world frame). Still
activities sit at about 45 deg/s, which is the fitting-noise floor of the motion data, not real movement.
"Effective-joint amplitude" = std over time of the 5 effective joints' rotation angle; it barely separates
activities because fitting noise inflates it, so give it little weight. "Amplitude CV" = how much amplitude
differs between recordings (people), a hint of natural between-person variability.

## Evidence 2: validation results of the current policy (run: DeepConvLSTM_ppda_magscale_llm_r1_e30_s1-2-3, macro F1 0.909)
| activity | precision | recall | F1 | most often confused with (share of its windows) |
|---|---|---|---|---|
| walking | 0.89 | 0.65 | 0.75 | climbing_down (0.21), climbing_up (0.13) |
| sitting | 0.92 | 0.97 | 0.95 | standing (0.03) |
| lying | 0.99 | 0.99 | 0.99 | - |
| climbing_down | 0.77 | 0.87 | 0.81 | walking (0.07), climbing_up (0.05) |
| running | 0.99 | 0.98 | 0.99 | - |
| standing | 0.92 | 0.92 | 0.92 | sitting (0.07) |
| climbing_up | 0.83 | 0.95 | 0.88 | walking (0.02) |
| jumping | 1.00 | 0.97 | 0.98 | standing (0.02) |

Caveats: the validation subjects are easier than the test subjects (every model scores 15-25 points
higher on validation). Classes at F1 >= 0.95 leave little room to improve; the main room is walking and the two
stair classes. Results vary by roughly +/-1 point between training seeds.

## Evidence 3: all augmentations under the same protocol (validation, 30 epochs, per-class F1 = mean over seeds)
| augmentation | seeds | macro F1 seed 1 | macro F1 mean | walking | sitting | lying | climbing_down | running | standing | climbing_up | jumping |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline, no augmentation | 1,2,3 | 86.63 | 87.52 | 0.71 | 0.90 | 0.99 | 0.85 | 0.96 | 0.82 | 0.80 | 0.98 |
| PPDA magnitude scaling, global sigma 0.2 | 1,2,3 | 92.36 | 91.25 | 0.77 | 0.95 | 0.99 | 0.81 | 0.99 | 0.92 | 0.89 | 0.98 |
| PPDA magnitude warping, sigma 0.2, 4 knots | 1 | 90.92 | 90.92 | 0.73 | 0.98 | 0.99 | 0.77 | 0.99 | 0.96 | 0.88 | 0.99 |
| PPDA time scaling, factor in [0.8, 1.2] | 1 | 90.08 | 90.08 | 0.86 | 0.86 | 0.99 | 0.84 | 0.98 | 0.82 | 0.92 | 0.95 |
| PPDA time warping, sigma 0.1, 4 knots | 1 | 89.39 | 89.39 | 0.76 | 0.93 | 0.99 | 0.80 | 0.99 | 0.86 | 0.84 | 0.98 |
| PPDA sensor noise + bias, sigma 0.2 | 1 | 92.14 | 92.14 | 0.82 | 0.95 | 0.99 | 0.85 | 0.98 | 0.91 | 0.89 | 0.98 |
| LLM round 1, activity-specific magnitude scaling | 1,2,3 | 90.86 | 90.93 | 0.75 | 0.95 | 0.99 | 0.81 | 0.99 | 0.92 | 0.88 | 0.98 |

Most single augmentations have only seed 1, so compare them with the "macro F1 seed 1" column (same seed,
like for like); the mean column is over the listed seeds. Seed-to-seed spread is roughly +/-1 point on validation.

## Evidence 1b: posture - median joint rotation angle in degrees (training subjects only)
| activity | PELVIS | L_SHOULDER | L_ELBOW | L_HIP | L_KNEE |
|---|---|---|---|---|---|
| walking | 4.4 | 47.1 | 30.9 | 23.1 | 62.8 |
| sitting | 6.5 | 50.3 | 66.4 | 60.2 | 73.8 |
| lying | 12.3 | 46.6 | 87.0 | 36.7 | 47.0 |
| climbing_down | 7.0 | 51.6 | 37.7 | 38.3 | 82.6 |
| running | 7.5 | 44.9 | 94.3 | 26.1 | 55.0 |
| standing | 4.6 | 52.5 | 30.9 | 12.5 | 12.4 |
| climbing_up | 9.2 | 45.5 | 44.7 | 31.9 | 48.6 |
| jumping | 5.9 | 51.8 | 42.0 | 12.9 | 19.3 |

Each value is the joint's rotation relative to its parent segment in the fitted body model, median over time and
then over recordings. Because the WHOLE angle is scaled, alpha changes a joint by about (alpha - 1) x angle:
e.g. alpha = 1.2 adds about 18 deg to a 90 deg joint but about 1 deg to a 5 deg joint. These are approximate:
the body model was fitted from 7 sensors, and the fit can split a rotation between a joint and its parent.
0 deg is the body model's rest pose, not an anatomical neutral, and some values are not anatomical (e.g. median
knee angle while walking); compare activities with each other rather than reading values as clinical angles.

## Previous round
The validation results above come from training with these parameters (round 1). Refine them; change only what the evidence supports.

```json
{
 "walking": {
  "mu": 1.0,
  "sigma": 0.15,
  "low": 0.8,
  "high": 1.15
 },
 "sitting": {
  "mu": 1.0,
  "sigma": 0.15,
  "low": 0.9,
  "high": 1.2
 },
 "lying": {
  "mu": 1.0,
  "sigma": 0.1,
  "low": 0.9,
  "high": 1.1
 },
 "climbing_down": {
  "mu": 1.05,
  "sigma": 0.1,
  "low": 0.95,
  "high": 1.2
 },
 "running": {
  "mu": 1.0,
  "sigma": 0.2,
  "low": 0.8,
  "high": 1.3
 },
 "standing": {
  "mu": 1.0,
  "sigma": 0.2,
  "low": 0.7,
  "high": 1.3
 },
 "climbing_up": {
  "mu": 1.05,
  "sigma": 0.1,
  "low": 0.95,
  "high": 1.2
 },
 "jumping": {
  "mu": 1.05,
  "sigma": 0.2,
  "low": 0.85,
  "high": 1.3
 }
}
```

## Constraints (values outside are clipped automatically)
- mu in [0.8, 1.2]; sigma in [0.0, 0.6] (the original paper used sigma in {0.1, 0.2, 0.4, 0.6}).
- 0.5 <= low <= mu <= high <= 1.5.
- sigma = 0 means a fixed factor alpha = mu (use mu = 1, sigma = 0 to switch the augmentation off for an activity).
- Keep the activity physically plausible: scaled movement must still look like the same activity
  (e.g. walking scaled too far may resemble stair climbing or running).

## Required output format
Exactly one ```json block with all 8 activities, keys spelled exactly as below:
```json
{
  "walking":       {"mu": 1.0, "sigma": 0.2, "low": 0.7, "high": 1.3, "why": "one short sentence"},
  "sitting":       {"mu": 1.0, "sigma": 0.2, "low": 0.7, "high": 1.3, "why": "..."},
  "lying":         {"...": "..."},
  "climbing_down": {"...": "..."},
  "running":       {"...": "..."},
  "standing":      {"...": "..."},
  "climbing_up":   {"...": "..."},
  "jumping":       {"...": "..."}
}
```
