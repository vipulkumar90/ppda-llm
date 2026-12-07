"""Step 1: per-activity motion statistics from the fitted WIMUSim motion (D) of training subjects.

Reads data/realworld/wimusim_params/realworld_p<subj>_<activity>_<n>_wimusim_params.pkl for TRAIN_SUBJECTS only
(no validation/test data), and writes llm_aug/motion_stats.json plus llm_aug/motion_stats.md (table for the prompt).

Background: D.orientation stores each joint's rotation RELATIVE TO ITS PARENT (quaternion w, x, y, z).
WIMUSim chains them from BASE outward (wimusim/utils.py resolve_child_pose). With few sensors, the fit can
put large frame-to-frame rotations in a parent joint that its child cancels, so per-joint local speeds are
misleading. The stored quaternions are also not unit length, so they are normalised before
measuring angles between frames. We therefore report two kinds of numbers:

  Sensor segments (world frame) - what the simulated IMUs actually experience:
    seg_speed_med_dps  median angular speed of each sensor's segment, deg/s, averaged over the 7 sensors
    seg_speed_p90_dps  90th percentile of the same (bursts of fast movement)
  Scaled joints that reach a sensor (EFFECTIVE_JOINTS, local frame) - what MagnitudeScaling multiplies:
    amplitude_deg      std over time of each joint's rotation angle, averaged over the 5 effective joints
    amplitude_cv       std/mean of amplitude across recordings of one activity: how much people differ
    median_angle_deg   per joint, median over time of its rotation angle (posture), then median over recordings.
                       MagnitudeScaling multiplies the whole angle, so alpha changes a joint by about (alpha-1)*angle.

    python llm_aug/motion_stats.py            # needs the ppda-env Python (torch, wimusim)
"""
import glob, json, os, pickle, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_aug.common import CLASSES, EFFECTIVE_JOINTS, FILE_ACTIVITY, PARAMS_DIR, TRAIN_SUBJECTS

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def quat_angle_deg(q):
    """Rotation angle of quaternions (w, x, y, z), shape (T, 4) -> (T,) degrees. Unaffected by quaternion length."""
    return np.degrees(2 * np.arctan2(np.linalg.norm(q[:, 1:], axis=1), np.abs(q[:, 0])))


def unit(q):
    """Normalise quaternions. The fitted D quaternions are NOT unit length (norms ~0.3-1.8 observed)."""
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def step_angle_deg(q):
    """Angle between consecutive orientations, (T, 4) -> (T-1,) degrees."""
    q = unit(q)
    dot = np.abs(np.sum(q[1:] * q[:-1], axis=1)).clip(max=1.0)
    return np.degrees(2 * np.arccos(dot))


def quat_mul(a, b):
    """Hamilton product of (T, 4) quaternions (w, x, y, z): rotation b applied in the frame of a."""
    aw, ax, ay, az = a.T; bw, bx, by, bz = b.T
    return np.stack([aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw], axis=1)


def world_orientations(D, B):
    """World-frame quaternion of every joint, chaining parent-relative rotations from BASE."""
    world = {"BASE": D.orientation["BASE"].detach().cpu().numpy()}
    for child, parent in B.child_parent_pairs:
        world[child] = quat_mul(world[parent], D.orientation[child].detach().cpu().numpy())
    return world


def recording_stats(path):
    d = pickle.load(open(path, "rb"))
    D, sr = d["D"], d["D"].sample_rate
    target = d["target"].cpu().numpy()
    assert len(np.unique(target)) == 1, f"{path}: more than one label"

    world = world_orientations(D, d["B"])
    seg = {imu: step_angle_deg(world[joint]) * sr for joint, imu in d["P"].joint_imu_pairs}
    angle = {j: quat_angle_deg(D.orientation[j].detach().cpu().numpy()) for j in EFFECTIVE_JOINTS}
    amp = {j: float(a.std()) for j, a in angle.items()}
    return dict(label=int(target[0]), n_frames=len(target), sample_rate=sr,
                seg_speed_med_dps=float(np.mean([np.median(v) for v in seg.values()])),
                seg_speed_p90_dps=float(np.mean([np.percentile(v, 90) for v in seg.values()])),
                per_sensor_speed_med_dps={k: float(np.median(v)) for k, v in seg.items()},
                amplitude_deg=float(np.mean(list(amp.values()))), per_joint_amplitude_deg=amp,
                median_angle_deg={j: float(np.median(a)) for j, a in angle.items()})


def main():
    recs = []
    for s in TRAIN_SUBJECTS:
        for p in sorted(glob.glob(f"{PARAMS_DIR}/realworld_p{s:03d}_*.pkl")):
            act = re.match(r"realworld_p\d+_([a-z]+)_\d+_", os.path.basename(p)).group(1)
            r = recording_stats(p)
            assert r["label"] == FILE_ACTIVITY[act], f"{p}: file name {act} != label {r['label']}"
            recs.append(dict(subject=s, file=os.path.basename(p), **r))

    def avg(R, k, nd=1): return round(float(np.mean([r[k] for r in R])), nd)
    acts = {}
    for i, name in enumerate(CLASSES):
        R = [r for r in recs if r["label"] == i]
        a = np.array([r["amplitude_deg"] for r in R])
        acts[name] = dict(
            label=i, n_recordings=len(R), n_subjects=len({r["subject"] for r in R}),
            duration_s=round(sum(r["n_frames"] / r["sample_rate"] for r in R), 1),
            seg_speed_med_dps=avg(R, "seg_speed_med_dps"), seg_speed_p90_dps=avg(R, "seg_speed_p90_dps"),
            per_sensor_speed_med_dps={k: round(float(np.mean([r["per_sensor_speed_med_dps"][k] for r in R])), 1)
                                      for k in R[0]["per_sensor_speed_med_dps"]},
            amplitude_deg=round(float(a.mean()), 2), amplitude_cv=round(float(a.std() / a.mean()), 3),
            median_angle_deg={j: round(float(np.median([r["median_angle_deg"][j] for r in R])), 1)
                              for j in EFFECTIVE_JOINTS})

    out = dict(source="fitted WIMUSim D, training subjects only", subjects=TRAIN_SUBJECTS,
               effective_joints=EFFECTIVE_JOINTS, activities=acts, recordings=recs)
    json.dump(out, open(f"{OUT_DIR}/motion_stats.json", "w"), indent=1)

    lines = ["| activity | recordings | duration s | sensor speed median °/s | sensor speed p90 °/s "
             "| effective-joint amplitude ° | amplitude CV across recordings |", "|---|---|---|---|---|---|---|"]
    for n, v in acts.items():
        lines.append(f"| {n} | {v['n_recordings']} | {v['duration_s']} | {v['seg_speed_med_dps']} | "
                     f"{v['seg_speed_p90_dps']} | {v['amplitude_deg']} | {v['amplitude_cv']} |")
    open(f"{OUT_DIR}/motion_stats.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print(f"\n{len(recs)} recordings -> {OUT_DIR}/motion_stats.json")


if __name__ == "__main__":
    main()
