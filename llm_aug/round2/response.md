## Reasoning

- **The main problem is walking windows labelled as stairs.** Walking recall is 0.65, and 21% of walking windows go to climbing_down. Climbing_down precision is only 0.77. Magnitude scaling has lowered climbing_down F1 from the baseline's 0.85 to 0.81, both with the global policy and in round 1. That points to augmented climbing_down data spreading into walking's region.
- **The posture table shows which direction causes the overlap.** Walking has a knee angle of about 63° and a hip angle of about 23°. Climbing_down has about 83° and 38°. When climbing_down is scaled with alpha < 1, it moves toward walking (alpha ≈ 0.76 brings the knee down to walking's value). Climbing_down also varies the least between people (CV 0.17). So I removed alpha < 1 for climbing_down and kept alpha > 1, which moves it away from every other class.
- **Walking can take a slightly wider upward range.** The validation subjects' walking looks more stair-like than the training walking. Letting walking's own data reach alpha = 1.2 covers that region while still looking like walking: the knee goes to about 75° (climbing_down is 83°) and the hip to about 28° (the stair classes are 32–38°). Global sigma 0.2, which has a wider walking range, gave walking a little higher F1 than round 1 (0.77 vs 0.75), though that gap is within seed noise.
- **Climbing_up has no clear safe direction, so I left it alone.** Scaling it with alpha < 1 moves its pelvis, elbow and hip toward walking, but alpha > 1 moves its knee toward walking. Its CV is also the lowest of all classes.
- **Standing gets a slightly wider range.** It has the highest between-person variability (CV 0.62). Its lower-body angles are about 12°, so even alpha = 1.35 changes them by only about 4°, which is safe.
- **Sitting, lying, running and jumping stay the same.** All four are already at F1 ≥ 0.95.

Round 1 (90.93) did not beat global sigma 0.2 (91.25), and seeds vary by about ±1 point, so I kept every change small. Judge round 2 on 3 seeds against the global sigma 0.2 policy, not against round 1 alone.

```json
{
  "walking":       {"mu": 1.0,  "sigma": 0.2,  "low": 0.8,  "high": 1.2,  "why": "Walking windows are lost to climbing_down, so walking's own data now reaches alpha 1.2, which is still short of stair knee and hip posture."},
  "sitting":       {"mu": 1.0,  "sigma": 0.15, "low": 0.9,  "high": 1.2,  "why": "F1 is 0.95 and alpha below 0.9 would pull hip and knee posture toward standing, so this is unchanged."},
  "lying":         {"mu": 1.0,  "sigma": 0.1,  "low": 0.9,  "high": 1.1,  "why": "F1 is 0.99, so there is nothing to gain; unchanged."},
  "climbing_down": {"mu": 1.05, "sigma": 0.1,  "low": 1.0,  "high": 1.2,  "why": "Alpha below 1 shrinks the 83 degree knee and 38 degree hip toward walking and it varies little between people, so only scale upward."},
  "running":       {"mu": 1.0,  "sigma": 0.2,  "low": 0.8,  "high": 1.3,  "why": "F1 is 0.99 and it is well separated from other classes; unchanged."},
  "standing":      {"mu": 1.0,  "sigma": 0.25, "low": 0.65, "high": 1.35, "why": "Highest between-person variability (CV 0.62), and its small lower-body angles barely change under scaling, so a slightly wider range is safe."},
  "climbing_up":   {"mu": 1.05, "sigma": 0.1,  "low": 0.95, "high": 1.2,  "why": "Recall is 0.95 and neither scaling direction clearly moves it away from walking, so this is unchanged."},
  "jumping":       {"mu": 1.05, "sigma": 0.2,  "low": 0.85, "high": 1.3,  "why": "F1 is 0.98; unchanged."}
}
```