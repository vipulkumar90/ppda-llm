"""Step 2 (after the LLM replies): extract, check and clip the proposed parameters.

    python llm_aug/validate_params.py --round 1

Reads llm_aug/round<N>/response.md (the full LLM reply, pasted as-is), takes the LAST ```json block
(or the whole file if it is plain JSON), and writes:
  round<N>/params_raw.json      exactly what the LLM proposed
  round<N>/params_clamped.json  {activity: {mu, sigma, low, high}} after clipping to LIMITS - used for training
Every clip is printed, so you can see where the LLM went outside the allowed ranges. Exits with an error
if an activity is missing or a value is not a number.
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_aug.common import CLASSES
from llm_aug.build_prompt import LIMITS

HERE = os.path.dirname(os.path.abspath(__file__))


def extract_json(text):
    blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.S)
    return json.loads(blocks[-1] if blocks else text)


def clamp(raw):
    out, notes = {}, []
    for act in CLASSES:
        if act not in raw:
            sys.exit(f"missing activity: {act}")
        p = raw[act]
        try:
            mu, sigma, low, high = (float(p[k]) for k in ("mu", "sigma", "low", "high"))
        except (KeyError, TypeError, ValueError) as e:
            sys.exit(f"{act}: bad or missing value ({e})")
        new_mu = min(max(mu, LIMITS["mu"][0]), LIMITS["mu"][1])
        new_sigma = min(max(sigma, LIMITS["sigma"][0]), LIMITS["sigma"][1])
        new_low = min(max(low, LIMITS["low_min"]), new_mu)
        new_high = max(min(high, LIMITS["high_max"]), new_mu)
        for k, old, new in [("mu", mu, new_mu), ("sigma", sigma, new_sigma), ("low", low, new_low), ("high", high, new_high)]:
            if abs(old - new) > 1e-9:
                notes.append(f"{act}.{k}: {old} -> {new}")
        out[act] = dict(mu=new_mu, sigma=new_sigma, low=new_low, high=new_high)
    extra = set(raw) - set(CLASSES)
    if extra:
        notes.append(f"ignored unknown keys: {sorted(extra)}")
    return out, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    d = f"{HERE}/round{a.round}"
    path = f"{d}/response.md"
    text = open(path).read() if os.path.exists(path) else ""
    if not text.strip():
        sys.exit(f"{path} is missing or empty: paste the full LLM reply into it and save the file first.")
    try:
        raw = extract_json(text)
    except json.JSONDecodeError as e:
        sys.exit(f"{path}: could not parse the JSON block ({e}). Check the reply was pasted completely.")
    out, notes = clamp(raw)
    json.dump(raw, open(f"{d}/params_raw.json", "w"), indent=1)
    json.dump(out, open(f"{d}/params_clamped.json", "w"), indent=1)
    print("\n".join(notes) if notes else "no values clipped")
    for act, p in out.items():
        print(f"{act:14s} mu={p['mu']:.2f} sigma={p['sigma']:.2f} range=[{p['low']:.2f}, {p['high']:.2f}]")
    print(f"-> {d}/params_clamped.json")


if __name__ == "__main__":
    main()
