#!/usr/bin/env bash
# Train baseline and/or single-augmentation (Sec. IV-B) runs on REALWORLD. Finished runs leave a DONE
# marker and are skipped on re-run. Run tags include epochs/seed, so different settings never collide.
#
# Options (all optional):
#   --method stda|ppda|both   which augmentation family to run          (default: both)
#   --seed "1"                seed(s), space-separated if several        (default: 1)
#   --epochs 30               number of epochs                           (default: 100)
#   --model NAME              DeepConvLSTM | AttendAndDiscriminate       (default: DeepConvLSTM)
#   --only REGEX              only run tags matching REGEX, e.g. 'rotation|jitter'
#   --no-baseline             skip the baseline run
#   --baseline-only           run only the baseline
#   --multi                   also run the slow combined (Sec. IV-C) runs
#   --repo DIR  --runs DIR    repo location / output folder (default: $REPO or ~/PPDA ; <repo>/runs)
# Examples:
#   bash run_all.sh --method ppda --seed 1 --epochs 30
#   bash run_all.sh --method stda --epochs 30 --no-baseline --only rotation
# Note: the baseline script hard-codes seeds 1 2 3, so --seed does not apply to it.
set -uo pipefail

REPO="${REPO:-$HOME/PPDA}"; RUNS=""; MODEL="DeepConvLSTM"; SEEDS="1"; EPOCHS=100
METHOD="both"; ONLY=""; DO_BASE=1; BASE_ONLY=0; DO_MULTI=0; NSUB=10

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method)        METHOD="$2"; shift 2;;
    --seed|--seeds)  SEEDS="$2"; shift 2;;
    --epochs)        EPOCHS="$2"; shift 2;;
    --model)         MODEL="$2"; shift 2;;
    --only)          ONLY="$2"; shift 2;;
    --no-baseline)   DO_BASE=0; shift;;
    --baseline-only) BASE_ONLY=1; shift;;
    --multi)         DO_MULTI=1; shift;;
    --repo)          REPO="$2"; shift 2;;
    --runs)          RUNS="$2"; shift 2;;
    -h|--help)       sed -n '2,20p' "$0"; exit 0;;
    *) echo "Unknown option: $1 (see --help)"; exit 1;;
  esac
done
[[ "$METHOD" =~ ^(stda|ppda|both)$ ]] || { echo "--method must be stda, ppda or both"; exit 1; }
[[ "$EPOCHS" =~ ^[0-9]+$ ]] || { echo "--epochs must be an integer"; exit 1; }
RUNS="${RUNS:-$REPO/runs}"
SEEDTAG="s${SEEDS// /-}"

export WANDB_MODE=offline      # no wandb account/login needed
export PYTHONPATH="$REPO"
export PYTHONUNBUFFERED=1
echo "repo=$REPO runs=$RUNS model=$MODEL method=$METHOD seeds='$SEEDS' epochs=$EPOCHS"

# run <tag> <script> <n_sub|none> [script args...]
run() {
  local tag="${MODEL}_$1" script="$2" nsub="$3"; shift 3
  local dir="${RUNS:?}/$tag"
  if [[ -n "$ONLY" && ! "$tag" =~ $ONLY ]]; then return; fi
  if [[ -f "$dir/DONE" ]]; then echo "[skip] $tag (already done)"; return; fi
  echo "[start] $tag  $(date)"
  rm -rf "$dir"; mkdir -p "$dir/w"
  ln -sfn "$REPO/data" "$dir/data"            # scripts expect ../data relative to cwd
  ln -sfn "$REPO/data" "$dir/w/data"          # some script versions use ./data
  [[ "$nsub" == "none" ]] && nsub_json=null || nsub_json=$nsub
  printf '{"model": "%s", "n_sub": %s, "comb_idx": 0}\n' "$MODEL" "$nsub_json" > "$dir/meta.json"
  ( cd "$dir/w" && python "$REPO/scripts/$script" "$@" ) 2>&1 | tee "$dir/train.log"
  if [[ ${PIPESTATUS[0]} -eq 0 ]]; then touch "$dir/DONE"; echo "[done] $tag  $(date)"
  else echo "[FAILED] $tag - see $dir/train.log"; fi
}

# ---------- Baseline (no augmentation) ----------
if [[ $DO_BASE -eq 1 || $BASE_ONLY -eq 1 ]]; then
  run "baseline_e$EPOCHS" realworld_baseline.py none --model "$MODEL" --epochs "$EPOCHS"
fi
[[ $BASE_ONLY -eq 1 ]] && { echo "Baseline done."; exit 0; }

# ---------- Sec. IV-B: single augmentations ----------
C=(--model "$MODEL" --epochs "$EPOCHS" --seeds $SEEDS)
S="_e${EPOCHS}_${SEEDTAG}"

if [[ "$METHOD" == "stda" || "$METHOD" == "both" ]]; then
  run "stda_magscale$S"  realworld_stda_indiv.py none "${C[@]}" --magscale --magscale_sigma 0.2
  run "stda_magwarp$S"   realworld_stda_indiv.py none "${C[@]}" --magwarp --magwarp_sigma 0.2 --magwarp_knot 4
  run "stda_timescale$S" realworld_stda_indiv.py none "${C[@]}" --timescale --timescale_scale_min 0.8 --timescale_scale_max 1.2
  run "stda_timewarp$S"  realworld_stda_indiv.py none "${C[@]}" --timewarp --timewarp_sigma 0.1 --timewarp_knot 4
  run "stda_rotation$S"  realworld_stda_indiv.py none "${C[@]}" --rotation
  run "stda_jitter$S"    realworld_stda_indiv.py none "${C[@]}" --jitter --jitter_sigma 0.2
fi
if [[ "$METHOD" == "ppda" || "$METHOD" == "both" ]]; then
  run "ppda_magscale$S"  realworld_ppda_indiv.py none "${C[@]}" --magscale --magscale_sigma 0.2
  run "ppda_magwarp$S"   realworld_ppda_indiv.py none "${C[@]}" --magwarp --magwarp_sigma 0.2 --magwarp_knot 4
  run "ppda_timescale$S" realworld_ppda_indiv.py none "${C[@]}" --timescale --timescale_scale_min 0.8 --timescale_scale_max 1.2
  run "ppda_timewarp$S"  realworld_ppda_indiv.py none "${C[@]}" --timewarp --timewarp_sigma 0.1 --timewarp_knot 4
  run "ppda_rotation$S"  realworld_ppda_indiv.py none "${C[@]}" --rotation --rotation_range_x=-25,25 --rotation_range_y=-25,25 --rotation_range_z=-25,25 --paramix
  run "ppda_noisebias$S" realworld_ppda_indiv.py none "${C[@]}" --noisebias --noisebias_sigma 0.2 --noisebias_bias_min -1.0 --noisebias_bias_max 1.0
  # LLM-guided, activity-specific MagnitudeScaling (round 1). See docs/llm_aug/LLM_AUGMENTATION_PLAN.md.
  run "ppda_magscale_llm_r1$S" realworld_ppda_indiv.py none "${C[@]}" --magscale --magscale_sigma 0.2 --activity_params "$REPO/llm_aug/round1/params_clamped.json"
  run "ppda_magscale_llm_r2$S" realworld_ppda_indiv.py none "${C[@]}" --magscale --magscale_sigma 0.2 --activity_params "$REPO/llm_aug/round2/params_clamped.json"
  # Control A: one strength-matched truncated setting for all activities (see docs/llm_aug/LLM_AUGMENTATION_PLAN.md, Attribution).
  run "ppda_magscale_ctrlA$S" realworld_ppda_indiv.py none "${C[@]}" --magscale --magscale_sigma 0.2 --activity_params "$REPO/llm_aug/controls/A_strength_matched.json"
  # Control B: round-1 LLM settings cyclically shifted by one activity in label order (Attribution rung B).
  run "ppda_magscale_ctrlB$S" realworld_ppda_indiv.py none "${C[@]}" --magscale --magscale_sigma 0.2 --activity_params "$REPO/llm_aug/controls/B_permuted_r1.json"
fi

# ---------- Sec. IV-C: combined augmentation, all subjects (very slow; opt-in) ----------
if [[ $DO_MULTI -eq 1 ]]; then
  M="_e${EPOCHS}_${SEEDTAG}"
  [[ "$METHOD" != "ppda" ]] && run "stda_multi$M" realworld_stda_multi.py "$NSUB" "${C[@]}" --n_sub "$NSUB" --comb_idx 0 --offline
  [[ "$METHOD" != "stda" ]] && run "ppda_multi$M" realworld_ppda_multi.py "$NSUB" "${C[@]}" --n_sub "$NSUB" --comb_idx 0 --offline --paramix
fi
echo "Finished. Next: evaluate with eval_cm.py (see instructions)."