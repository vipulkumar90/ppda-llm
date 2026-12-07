# Task: choose activity-specific augmentation parameters for a human activity recognition model

You are helping tune a physics-based data augmentation for wearable-sensor activity recognition. Reply with
a short reasoning section and then ONE JSON code block in the exact format given at the end.

## Setup
- Dataset: REALWORLD. 8 activities, label index order: 0=walking, 1=sitting, 2=lying, 3=climbing_down, 4=running, 5=standing, 6=climbing_up, 7=jumping.
- 7 body-worn IMUs (accelerometer + gyroscope): head, waist, chest, left upper arm, left forearm, left thigh, left shin.
- Classifier: DeepConvLSTM on 1-second windows. Validation = 2 unseen subjects. Test = 2 other unseen subjects.
- Augmentation: a biomechanical simulator (WIMUSim) replays each recorded movement, fitted as a sequence of
  joint rotations, and synthesises new IMU signals. "MagnitudeScaling" multiplies the rotation angle of 9 joints
  (pelvis, both shoulders, elbows, hips, knees) by a factor alpha. One alpha is drawn per window and shared by
  all 9 joints. alpha > 1 = larger joint rotations, alpha < 1 = smaller. The scaling is applied to the WHOLE
  joint angle (posture included), not only to the swing around the mean. The label is kept unchanged.
  It is applied to 50% of training batches; the rest use unmodified simulated data.
- Currently: one global setting for all activities: mu = 1.0, sigma = 0.2, no bounds.
- New option: per activity, alpha ~ Normal(mu, sigma) truncated to [low, high].

## Evidence 1: motion statistics per activity (training subjects only)
| activity | sensor speed median deg/s | sensor speed p90 deg/s | scaled-joint amplitude deg | amplitude CV across recordings | recordings | minutes of data |
|---|---|---|---|---|---|---|
| walking | 142.6 | 260.6 | 10.09 | 0.181 | 10 | 106 |
| sitting | 46.7 | 101.8 | 11.42 | 0.385 | 10 | 105 |
| lying | 43.8 | 94.1 | 11.71 | 0.385 | 10 | 105 |
| climbing_down | 163.2 | 307.9 | 15.19 | 0.136 | 12 | 84 |
| running | 256.5 | 471.3 | 12.03 | 0.24 | 18 | 91 |
| standing | 43.1 | 92.2 | 9.89 | 0.487 | 11 | 100 |
| climbing_up | 164.8 | 314.6 | 16.44 | 0.098 | 12 | 95 |
| jumping | 228.5 | 450.7 | 8.65 | 0.254 | 10 | 16 |

How to read it: "sensor speed" = how fast the body segments carrying sensors rotate (world frame). Still
activities sit at about 45 deg/s, which is the fitting-noise floor of the motion data, not real movement.
"Scaled-joint amplitude" = std over time of the 9 scaled joints' rotation angle; it barely separates
activities because fitting noise inflates it, so give it little weight. "Amplitude CV" = how much amplitude
differs between recordings (people), a hint of natural between-person variability.

## Evidence 2: validation results of the current policy (run: DeepConvLSTM_ppda_magscale_e30_s1, macro F1 0.924)
| activity | precision | recall | F1 | most often confused with (share of its windows) |
|---|---|---|---|---|
| walking | 0.82 | 0.76 | 0.79 | climbing_down (0.13), climbing_up (0.10) |
| sitting | 0.99 | 0.97 | 0.98 | standing (0.03) |
| lying | 0.99 | 0.99 | 0.99 | - |
| climbing_down | 0.82 | 0.78 | 0.80 | walking (0.17), climbing_up (0.03) |
| running | 0.99 | 0.98 | 0.99 | - |
| standing | 0.92 | 0.99 | 0.95 | - |
| climbing_up | 0.87 | 0.95 | 0.91 | walking (0.02) |
| jumping | 1.00 | 0.97 | 0.98 | standing (0.02) |

Caveats: the validation subjects are easier than the test subjects (every model scores 15-25 points
higher on validation). Classes at F1 >= 0.95 leave little room to improve; the main room is walking and the two
stair classes. Results vary by roughly +/-1 point between training seeds.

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
