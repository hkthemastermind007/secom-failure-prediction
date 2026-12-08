# SECOM: predicting wafer line-test failures from process sensors

MEC E 594 (Applied Machine Learning) final project, Group 4: Harshit Kanwar, Purvang Mistry, Balaji Mohan and Yiwei Peng. University of Alberta, Fall 2026.

## Question

Can 590 anonymous semiconductor fab sensors rank production runs by failure risk well enough that reviewing the top 20% of runs catches at least 60% of failures?

## Answer

On a random cross-validation split, partly: the random forest reaches ROC AUC 0.735 and AP 0.182 (prevalence 0.066), but recall at a 20% review budget is about 0.48. When the model is trained on earlier runs and tested on later runs, which is how it would be used, it ranks failures at about chance level. The target is not met. On a random split these results match the published UCI baseline: at the baseline's review rate of about 28%, the random forest's balanced error rate is 0.328 against the published 0.335. The notebook traces the drop to a changing failure rate, a logging change in a block of sensors, and too few failures to choose reliably between models.

| Evaluation | Model | ROC AUC | AP | Prevalence | Recall at 20% review |
|---|---|---|---|---|---|
| Random 5-fold CV (mean) | Random forest | 0.735 | 0.182 | 0.066 | 0.480 |
| Random 5-fold CV (mean) | Hist gradient boosting | 0.699 | 0.208 | 0.066 | 0.500 |
| Later period (471 runs) | Selected: random forest, cleaned sensors | 0.526 (95% CI 0.42 to 0.63) | 0.063 | 0.055 | 0.231 |
| Later period | Runner-up on development data | 0.625 (95% CI 0.51 to 0.73) | 0.081 | 0.055 | 0.423 |
| Later period | Follow-up: soft-voting ensemble of the top 3 development models | 0.580 (95% CI 0.46 to 0.69) | 0.070 | 0.055 | 0.308 |

Reaching 60% recall on the later runs would need 52% of runs reviewed with the selected model, or 44% with the ensemble. Full results, figures and discussion are in the notebook (sections 9 to 15).

## Response to the feasibility review

| Feedback on the initial feasibility report | Where the final project answers it |
|---|---|
| 272 vs 446 sensors: which features does each experiment use? | Notebook sections 4.1 and 8.1 (feature-set map: rule, sensors used, experiments) |
| When are sensor measurements available relative to the process and the final test? | Section 14.1: SECOM has one timestamp per run and no sensor timing; what the fab would need to confirm |
| Investigate the random vs chronological gap | Sections 4.3, 4.6, 10, 10.1, 10.2 (seed stability) and 12 |
| Analyse false positives and false negatives | Sections 9 and 9.1 |
| Compare a smaller sensor subset with the full set | Sections 8, 8.1, 10.1 and 13 |
| Cost-sensitive metrics and realistic early-warning decisions | Sections 11 and 11.1 (the feasibility business case recomputed) |
| Responsible-AI points (false alarms, IP, drift, human oversight) | Section 14.2 |

## Repository layout

```
data/            SECOM_data.xlsx and its source note
notebooks/
  SECOM_Final.ipynb    the submitted analysis, executed with outputs
  archive/             earlier feasibility and draft notebooks, kept for history
src/
  secom_utils.py       data loading, preprocessing pipeline, models, metrics
results/         tables (.csv), figures/ (.png), run_manifest.json, environment.json
                 (results/README.md says which notebook section made each file)
docs/            feasibility report and final presentation (PDF)
requirements.txt
LICENSE          MIT for the code; the dataset keeps its CC BY 4.0 licence
```

## How to run

Locally:

```
pip install -r requirements.txt
jupyter notebook notebooks/SECOM_Final.ipynb    # then Run All
```

On Google Colab, either:

- upload `notebooks/SECOM_Final.ipynb` to Colab, put `SECOM_data.xlsx` in the Files panel (`/content`), and Run All. The notebook contains an exact copy of `src/secom_utils.py` and writes it next to itself when the `src/` folder is missing; or
- clone the repository and run it from there:

```
!git clone https://github.com/hkthemastermind007/secom-failure-prediction.git
%cd secom-failure-prediction
!pip install -q -r requirements.txt
# open notebooks/SECOM_Final.ipynb and Run All
```

Colab ships its own package versions, so random forest scores can differ slightly from the saved outputs. Install `requirements.txt` and restart the runtime to reproduce them exactly.

A full run takes about four minutes on a laptop. All randomness uses seed 42, and the notebook records package versions and the workbook's SHA-256 hash in `results/environment.json`. Results were produced with the versions pinned in `requirements.txt`. Other scikit-learn versions can shift random forest scores slightly.

## Method in brief

- Preprocessing (fitted on training rows only, inside one scikit-learn Pipeline): drop constant sensors and sensors more than 50% missing, median imputation, optional missing-value indicators, optional removal of near-duplicate sensors (|r| > 0.95), optional ANOVA top-k selection, standardisation for logistic regression.
- Models: dummy baseline, L2 logistic regression, random forest, histogram gradient boosting, and an isolation forest novelty detector. Class weights handle the 6.6% failure rate.
- Evaluation: random stratified 5-fold CV, plus a chronological design. The first 70% of runs (by time) is the development period, split into three expanding windows for tuning and model selection. The final model is refitted on all development runs and scored once on the later 30%.
- Extras: comparison with the published UCI baseline, bootstrap confidence intervals, a selection-stability check, a seed-stability check across ten random seeds, a follow-up soft-voting ensemble with L1 and mutual-information sensor selection, cost-sensitivity analysis and the feasibility business case recomputed, drift diagnostics, a PCA view, an expanding vs sliding retraining experiment, and SHAP explanations.

## Limitations

The later period was examined in an earlier version of this project, so it is a retrospective check, not an untouched hold-out. It contains only 26 failures. Sensors are anonymous and SECOM records no read time per sensor, so whether any warning would come early enough to act on is unknown (section 14.1). Cost figures are illustrative. The ensemble in section 10.1 was added after the later results had been seen and is reported as a follow-up.

## Data

McCann, M. and Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 (licensed CC BY 4.0).
