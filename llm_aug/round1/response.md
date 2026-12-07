**Reasoning**

- **Where the errors are.** Most remaining error is walking mixed up with the two stair classes. Of climbing_down windows, 17% are predicted as walking. Of walking windows, 13% are predicted as climbing_down and 10% as climbing_up. Every other class already has F1 ≥ 0.95, so changes there can't gain much and should mostly avoid doing harm.
- **Why the current setting hurts.** The scaling multiplies the whole joint angle, posture included. A stair window scaled down (α < 1) has less hip and knee flexion, so it looks like walking but still carries a stair label. A walking window scaled up drifts toward stair-like flexion but keeps the walking label. The current N(1, 0.2) with no bounds produces both cases often, which teaches the model that walking and stairs overlap. My fix is to make the bounds asymmetric:
  - Stairs can only be scaled up or slightly down, which moves them away from walking.
  - Walking can be scaled down, with only a small upward margin.
- **How wide to make each range.** I matched sigma roughly to the amplitude CV, which hints at how much people differ:
  - Stairs vary least between people (CV 0.10–0.14), so they get a narrow sigma of 0.1.
  - Walking (0.18) gets about 0.15, to cover new subjects without crossing into stair territory.
  - Running (0.24) and jumping (0.25) can take about 0.2.
- **Still activities.** Their motion is fitting noise, so scaling them mostly changes posture:
  - **Sitting:** scaling it down straightens the hips and knees toward standing, which is its only confusion (3%), so its lower bound stays near 1.
  - **Lying:** a large pelvis rotation (the body lying flat) shouldn't be distorted much, so it gets a tight range.
  - **Standing:** its joint angles are close to zero, so scaling changes little. It can keep a wider range and still be robust to noise.
- **Jumping.** It has very little data (16 minutes), so variety from augmentation helps. Its only confusion is with standing (2%), so I limit scaling down.
- **Testing it.** Seed noise is about ±1 point and the validation subjects are easier than the test subjects. Run at least 3 seeds and judge mainly on F1 for walking and the stair classes, not on macro F1. Also consider an ablation that changes only walking and the two stair classes, so you can see what the asymmetric bounds do on their own.

```json
{
  "walking":       {"mu": 1.0,  "sigma": 0.15, "low": 0.8,  "high": 1.15, "why": "Covers between-person variability (CV 0.18) but caps upscaling so walking doesn't look like stair climbing, its main confusion."},
  "sitting":       {"mu": 1.0,  "sigma": 0.15, "low": 0.9,  "high": 1.2,  "why": "Limits downscaling, which straightens hips and knees toward a standing posture, its only confusion."},
  "lying":         {"mu": 1.0,  "sigma": 0.1,  "low": 0.9,  "high": 1.1,  "why": "Already near perfect and its large posture angles become implausible if scaled much, so the range is tight."},
  "climbing_down": {"mu": 1.05, "sigma": 0.1,  "low": 0.95, "high": 1.2,  "why": "Low natural variability; bounds lean upward because scaled-down descents look like walking while keeping the stair label."},
  "running":       {"mu": 1.0,  "sigma": 0.2,  "low": 0.8,  "high": 1.3,  "why": "Near-perfect class with high between-person variability (CV 0.24), so the default spread is safe within plausible bounds."},
  "standing":      {"mu": 1.0,  "sigma": 0.2,  "low": 0.7,  "high": 1.3,  "why": "Joint angles are close to zero, so scaling mainly adds noise robustness without changing posture class."},
  "climbing_up":   {"mu": 1.05, "sigma": 0.1,  "low": 0.95, "high": 1.2,  "why": "Lowest variability (CV 0.10); scaled-down ascents labeled climbing_up likely cause its walking false positives, so downscaling is limited."},
  "jumping":       {"mu": 1.05, "sigma": 0.2,  "low": 0.85, "high": 1.3,  "why": "Very little data, so it benefits from varied amplitudes, with limited downscaling to avoid standing-like windows."}
}
```