# LLM-guided, activity-specific PPDA on REALWORLD

This is a fork of [STRCWearlab/PPDA](https://github.com/STRCWearlab/PPDA) (Nobuyuki Oishi, Philip Birch, Daniel Roggen and Paula Lago). The original code belongs to them, and the upstream repository does not state a license. This branch (`llm-guided-augmentation`) adds one experiment on the REALWORLD dataset: can a large language model (LLM) choose, for each activity, how strongly PPDA should scale body motion?

The short answer from our runs is no. The LLM's choices did not beat the single shared setting that PPDA already uses. Everything needed to inspect or repeat the experiment is here, apart from the data, trained models and logs.

**Paper:** Vipul Kumar, Elsen Ronando, Haru Kaneko and Sozo Inoue, "Can an LLM Tune Physics-Based IMU Augmentation per Activity? A Controlled Study on the REALWORLD HAR Dataset", SOFT Kyushu 2026 (in preparation).

## The idea

PPDA makes extra training data by scaling recorded body motion and re-simulating the inertial measurement unit (IMU) signals with WIMUSim. The scaling factor alpha is drawn from one Gaussian, N(1, 0.2^2), for every activity. How far a motion can be scaled and still look like its activity probably differs between activities: lying is nearly still, running is not. An LLM has read a lot of text about human movement, so we asked whether it can state those limits.

For each activity the LLM returns a mean, a spread, a lower and an upper bound, and a reason. We turn each reply into a truncated Gaussian for alpha and use it in place of the shared one.

![Pipeline: motion statistics and validation scores go into a prompt, the LLM replies per activity, a validator clips the values, and PPDA trains with per-activity alpha](assets/llm_guided/pipeline.svg)

*Pipeline for one round. The prompt contains training-subject motion statistics and the current model's validation scores. A validator clips the reply (mean 0.8 to 1.2, spread at most 0.6, bounds between 0.5 and 1.5). The test subjects are used only for the final score. Round 2 repeats the loop with round 1's validation scores in the prompt.*

## Setup

| Item | Value |
|---|---|
| Dataset | REALWORLD, 8 activities: sitting, lying, standing, walking, stairs up, stairs down, running, jumping |
| Split by subject | train 1-5 and 8-12, validation 6-7, test 13-15 |
| Model | DeepConvLSTM, 30 epochs, 3 seeds |
| Augmentation | PPDA magnitude scaling only (`--magscale --magscale_sigma 0.2`), with per-activity alpha where noted |
| LLM | Claude Opus 5.5, high effort, chat interface, no temperature set; prompt pasted by hand, one reply per round |
| Metric | Macro F1 (mean of per-class F1), in percent |

Six configurations were compared:

- **No augmentation.**
- **Shared distribution:** the original PPDA setting, N(1, 0.2^2) for all activities.
- **LLM round 1 and round 2:** per-activity truncated Gaussians from the LLM.
- **Control A:** one distribution for all activities with round 1's overall mean and spread. It tests whether the gain comes from the LLM's per-activity choices or only from a narrower range.
- **Control B:** round 1's settings shifted by one activity in label order, so each activity gets another activity's setting. It tests whether the settings fit their own activity.

![Bars of the alpha range per activity for the shared setting, LLM round 1, LLM round 2 and Control A](assets/llm_guided/alpha_settings.png)

*Alpha per activity (thick bar: mean plus or minus one spread; thin line: allowed range; grey band: the shared range). The LLM kept lying and the stairs narrow and gave standing, running and jumping more room.*

## Results

Mean macro F1 over three seeds, plus or minus the sample standard deviation:

| Configuration | Validation (%) | Test (%) |
|---|---|---|
| No augmentation | 87.5 +/- 1.2 | 65.8 +/- 5.9 |
| Shared distribution | **91.2** +/- 1.0 | **74.5** +/- 2.7 |
| LLM round 1 | 90.9 +/- 0.3 | 72.7 +/- 1.5 |
| LLM round 2 | 89.8 +/- 1.9 | 72.6 +/- 2.8 |
| Control A | 90.3 +/- 0.7 | 70.4 +/- 3.0 |
| Control B | 90.1 +/- 1.4 | 70.4 +/- 0.3 |

![Macro F1 on validation and test for each configuration, with seed dots](llm_aug/figures/fig1_macro_f1.png)

*Macro F1 on validation (2 subjects) and test (3 subjects). Bars are means, dots are seeds, error bars are the sample standard deviation; every arm has 3 seeds. Light grey bars are the other original PPDA methods. "Placement + paramix" is the original PPDA sensor-placement augmentation (rotation plus paramix). The dashed line is the shared distribution.*

What the runs show:

- **Shared PPDA helps.** Test macro F1 rose from 65.8 to 74.5. The gain was large on seeds 1 and 3 (+15.7 and +10.7 points) and absent on seed 2 (-0.3).
- **The LLM did not improve on it.** Both rounds were about 2 points below the shared distribution on test (-1.8 and -1.9), most on seed 3. We counted differences under 2 points as no improvement.
- **The controls do not settle where the LLM's value, if any, comes from.** Round 1 was 2.3 points above Control A on test, but on two of three seeds, and only 0.6 above on validation. Against Control B it was 0.8 above on validation and 2.3 on test.
- **Another PPDA method is far stronger.** Sensor placement (rotation plus paramix, original PPDA setting) reaches 90.0 +/- 1.5% test macro F1 and almost removes walking-to-running errors (0 to 2% of walking windows, against 22 to 45% for the shared MagScale on test). The LLM was tested on a weaker augmentation than the best one available, and sensor placement is the planned base arm for a follow-up.
- **The LLM chose narrow distributions.** The effective spread of alpha per activity was 0.05 to 0.15 in round 1 and 0.05 to 0.18 in round 2, against 0.20 for the shared setting. Effective means stayed between 0.98 and 1.09.

![Four activities: the LLM's round 1 truncated Gaussian drawn over the shared N(1, 0.2^2)](assets/llm_guided/gauss_compare.png)

*Round 1 truncated Gaussians against the shared distribution for four activities.*

### Validation and test errors differ

On validation, almost all walking errors were predictions of stairs, and at most 2.8% of walking windows were predicted as running. On test, 20 to 35% of walking windows were predicted as running in every magnitude-scaling configuration. The validation subjects therefore showed little of the walking-to-running confusion that the test subjects produced, and the LLM's stated reason for walking did not hold on validation.

![Predicted classes of true walking windows on validation and test](llm_aug/figures/fig4_walking_predictions.png)

*Predicted classes of true walking windows, pooled over three seeds.*

### Limits

- One dataset, one model, three seeds, and three test subjects. Differences of 2 points or less are within seed noise here.
- One LLM, prompted by hand, one reply per round and no repeated sampling, so we cannot say how much the answer varies between replies.
- Only magnitude scaling was tuned. The other PPDA augmentations were not.
- The round 1 prompt says the test split has 2 subjects. It has 3 (subjects 13 to 15).

## What this branch adds

| Path | Contents |
|---|---|
| `simuaug/augmentations/ppda/augmentations.py`, `simuaug/dataloaders.py`, `scripts/realworld_ppda_indiv.py` | Optional `--activity_params FILE` for a per-activity truncated Gaussian. Without it, behaviour is unchanged. |
| `llm_aug/` | Motion statistics, prompt builder, parameter validator, the round 1 and 2 prompts and replies, Control A and B settings, figure scripts and report data |
| `run_all.sh` | Runs the baseline and the single-augmentation arms, including the LLM rounds and both controls |
| `eval_cm.py`, `make_cm.py` | Evaluate saved models on the validation or test split and make confusion matrices |

## Repeat the experiment

Data setup is described in [data/README.md](data/README.md). The `llm_aug` scripts read the training and validation subjects only, never the test split, when they build a prompt.

```bash
# 1. Motion statistics of the training subjects
python llm_aug/motion_stats.py

# 2. Build the prompt, paste it into the LLM, save the full reply as llm_aug/round1/response.md
python llm_aug/build_prompt.py --round 1

# 3. Extract and clip the reply (writes params_raw.json and params_clamped.json)
python llm_aug/validate_params.py --round 1

# 4. Train: baseline, shared PPDA magnitude scaling, LLM rounds, controls (3 seeds, 30 epochs)
bash run_all.sh --method ppda --seed "1 2 3" --epochs 30

# 5. Evaluate on validation (used for the next prompt) or test
python eval_cm.py --repo . --split val
python eval_cm.py --repo . --split test

# Round 2 reuses step 2 with feedback from round 1's validation results
python llm_aug/build_prompt.py --round 2 --feedback_tag DeepConvLSTM_ppda_magscale_llm_r1_e30
```

Figures: `python llm_aug/make_gauss_compare.py` draws the distribution comparison above from `llm_aug/round1/params_clamped.json`. The result figures in `llm_aug/figures/` are drawn by `llm_aug/make_figures.py` from CSV tables that `llm_aug/make_report_data.py` builds from saved predictions. Predictions, results and those CSVs are not in this repository, so these two scripts run only on a machine that has the trained runs.

Set `WANDB_ENTITY` if you want Weights & Biases logging. `run_all.sh` sets `WANDB_MODE=offline`.

---

# Original PPDA README (upstream)

This repository contains the implementation of **Physically Plausible Data Augmentation (PPDA) for wearable Inertial Measurement Unit (IMU)-based Human Activity Recognition (HAR)**

[📄 Read our paper (arXiv)](https://arxiv.org/abs/XXXX.XXXXX)  

---

![Comparison of Physically Plausible Data Augmentations (PPDA) and Signal Transformation-based Data Augmentations (STDA)](assets/ppda-vs-stda.jpg)

*Figure: PPDAs introduce physically plausible variations in wearable IMU data using physics simulation, compared to conventional STDAs which directly apply signal transformations.*

## 📌 Introduction

This repository provides the official implementation of **Physically Plausible Data Augmentation (PPDA)** for **wearable IMU-based Human Activity Recognition (HAR)**. PPDA uses the WIMUSim physics simulation framework to generate realistic variations in:

- **Movement Amplitude**
- **Movement Speed**
- **Sensor Placement**
- **Hardware-related Effects** (noise and bias)

These augmentations help improve model generalization and reduce the need for large-scale labeled data collection, compared to traditional **Signal Transformation-based Data Augmentations (STDAs)**.


## ⚙️ Installation

### Prerequisites
- Python 3.10 or higher
- Git

1. **Clone this repository and WIMUSim repository**  
```bash
git clone https://github.com/vipulkumar90/ppda-llm.git
git clone https://github.com/STRCWearlab/WIMUSim.git
cd ppda-llm
```

2. Install dependencies
```bash
% 
pip install -e WIMUSim
pip install -r requirements.txt
```

3. Configure environment variables
Set the `WANDB_ENTITY` environment variable to your Weights & Biases entity name.
```text
WANDB_ENTITY=`replace_with_your_wandb_entity`
```

3. Prepare datasets
Download datasets (REALDISP, REALWORLD, MM-Fit) as described in [data/README.md](data/README.md).

## 🧪 Running Scripts
### Individual Augmentation Assessment (Paper Section IV.B)
Run the following command to assess individual augmentations (e.g. MM-Fit dataset): 
```bash
# Movement amplitude scaling
python scripts/mmfit_ppda_indiv.py --magscale --magscale_sigma 0.2
# Movement amplitude warping
python scripts/mmfit_ppda_indiv.py --magwarp --magwarp_sigma 0.2 --magwarp_knot 4
# Movement speed scaling
python scripts/mmfit_ppda_indiv.py --timescale --timescale_scale_min 0.8 --timescale_scale_max 1.2
# Movement speed warping
python scripts/mmfit_ppda_indiv.py --timewarp --timewarp_sigma 0.1 --timewarp_knot 4
# Sensor rotation/placement variation
python scripts/mmfit_ppda_indiv.py --rotation --rotation_range_x -25,25 --rotation_range_y -25,25 --rotation_range_z -25,25
# Noise and bias addition
python scripts/mmfit_ppda_indiv.py --noisebias --noisebias_sigma 0.2
```

### Multi-Augmentation Assessment (Paper Section IV.C)
Run the following command to assess multiple augmentations (e.g. MM-Fit dataset):
```bash
# Run with default configuration (all augmentations enabled)
python scripts/mmfit_ppda_multi.py
```

Note: For other datasets, use the corresponding scripts (e.g., realdisp_ppda_indiv.py, realworld_ppda_multi.py).

## 📚 Citation
<!-- Include bibtex info -->

## 🙏 Acknowledgements

Parts of this repository are adapted from [dl_har_public](https://github.com/STRCSussex-UbiCompSiegen/dl_har_public).  
We thank the authors for making their code available.

