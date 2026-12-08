# SECOM: predicting wafer line-test failures from process sensors

[![tests](https://github.com/hkthemastermind007/secom-failure-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/hkthemastermind007/secom-failure-prediction/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hkthemastermind007/secom-failure-prediction/blob/main/research/SECOM_Final.ipynb)

MEC E 594 (Applied Machine Learning) final project, Group 4: Harshit Kanwar, Purvang Mistry, Balaji Mohan and Yiwei Peng. University of Alberta, Fall 2026.

The repository has three main documents: this README (overview, where things are, how to run training and evaluation), the [model card](MODEL_CARD.md) for the selected model, and the [architecture and next steps](ARCHITECTURE.md), with diagrams of how the model could be deployed.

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

![Selected model on the later 471 runs: ROC and precision-recall curves, the confusion matrix at a 20% review budget, and cumulative gain against random review](results/figures/later_evaluation.png)

The selected model on the later runs (notebook section 9). At a 20% review budget it raises 95 alerts: 6 real failures and 89 false alarms, with 20 failures missed. Its gain curve (bottom right) stays close to random review.

## Response to the feasibility review

Marcin Mizianty's feedback on the feasibility report (score 9.5) had two deductions, four recommendations and an overall direction. Each is answered below, with the notebook section to check.

| Feedback | What we did | Notebook |
|---|---|---|
| Deduction (data context): 590 sensors reduced to about 272 on one slide, 446 used in the results; which features does each experiment use? | Both are stages of one cleaning chain on the whole dataset: 590 sensors, minus 116 constant or all-missing and 28 more than 50% missing, gives 446 (the "cleaned" set); dropping one of each sensor pair with \|r\| > 0.95 then gives 272 (the "correlation-filtered" set). Models learn these rules from their own training rows, so on the development runs the sets have 444 and 271 sensors. The selected model uses the cleaned set; a feature-set map lists every set's rule, size and the experiments that use it. | 4.1, 8.1; `results/feature_set_map.csv` |
| Deduction (technical approach): when are sensor measurements available relative to the production stages and the final test? | SECOM cannot say: each run has one timestamp (the test point) and the sensors are anonymous, with no process step or read time. We state this as a limit on the business case, treat our results as an upper bound for an early-warning model, and list what the fab would need to provide (a sensor-to-step map, then retraining on sensors read before a decision point). | 14.1 |
| Investigate the gap between random and chronological validation | Traced to a falling failure rate (7.1% to 5.5%), a logging change in a block of 20 sensors, 60 sensors shifting, a high-risk run group that disappears, and too few failures to rank models reliably (development and later scores are not positively related; the random seed alone moves the later score from 0.49 to 0.60). | 4.2, 4.3, 4.6, 10, 10.1, 10.2, 12 |
| Prioritise appropriate validation and analyse false positives and false negatives | Model choice uses only time-ordered expanding windows on the earlier 70% of runs; the later 471 runs are held out for the final check. At a 20% review budget the selected model catches 6 failures, misses 20 and raises 89 false alarms; caught and missed failures are compared by month and with SHAP. | 5, 9, 9.1, 13 |
| Test whether a smaller sensor subset keeps the useful information, compared with the larger set | Ten feature sets compared, from 10 to 460 sensors. A 10-sensor model keeps about 74% of the development score and scores 0.558 on the later runs against 0.526 for all 444; L1 and mutual-information selection were tried as follow-ups. | 8, 8.1, 10.1, 13 |
| Connect the evaluation to the business goal with cost-sensitive metrics or alert thresholds, and discuss whether early-warning decisions are realistic | Review budgets from 5% to 50%, total cost of each policy under several cost assumptions, and the feasibility business case recomputed: the model adds about $240K a year over random checks, against a $300K first-year cost. Whether any alert is early enough depends on sensor timing (previous rows). | 11, 11.1, 14.1 |
| Overall: emphasise understanding the data, generalisation over time and trade-offs over maximising performance | The project is built around the time-ordered test and its failure; the README answer above and the findings section report that the 60% target is not met and why. | 4, 9 to 12, 15 |

The responsible-AI points the feedback praised (false alarms, intellectual property, drift, human oversight) are revisited with the final results in section 14.2.

## Why the best score is 0.735 under random cross-validation but 0.58 under chronological evaluation

The best ROC AUC in the project is 0.735, from a random forest under random cross-validation. The best under chronological evaluation is 0.580, from a soft-voting ensemble. The gap comes from the validation design, not from the models.

| | Random stratified 5-fold cross-validation | Chronological hold-out |
|---|---|---|
| Design | All 1,567 runs shuffled into five class-balanced folds; each fold tested once; scores averaged | Trained on the first 1,096 runs by timestamp (19 July to 26 September 2008); scored once on the 471 later runs, which include 26 failures |
| Question | Do the sensors carry signal, and which model family captures it? | Does the model generalise to runs later in time? |
| Best ROC AUC | 0.735 ± 0.019 (random forest) | 0.580, 95% CI 0.46 to 0.69 (soft-voting ensemble of the top 3) |
| Random forest, cleaned sensors | 0.735 | 0.526, 95% CI 0.42 to 0.63 (the model selected on development data) |
| Recall at 20% review | 0.48 (random forest) | 0.23, 6 of 26 (selected model); 0.31, 8 of 26 (ensemble) |

The fairest comparison is the same random forest on the same sensors under both designs: 0.735 against 0.526. The ensemble recovers part of that drop, reaching 0.580, but stays well below 0.735.

Random cross-validation lets look-ahead into the training data. Folds mix runs from all three months, so the model trains on September and October runs and is tested on July and August runs. A deployed model never has that information: every new run comes after its training data.

Random folds also hide distribution shift, because training and test sets always come from the same mix of periods. Between the development and later periods (notebook sections 4.2, 4.3, 4.6 and 12):

- The failure rate fell from 7.1% to 5.5%, a prior shift.
- A block of 20 sensors changed its missing-value pattern, consistent with a logging change.
- 60 sensors shifted their distributions (Kolmogorov-Smirnov test), a covariate shift.
- A high-risk cluster of runs found in the PCA disappeared.

Chronological evaluation exposes all of these, so its estimates are lower and are the ones that apply to deployment.

Using all 1,567 runs doesn't close the gap. A deployed model would be retrained on all history and then score future runs. The expanding-window evaluation simulates this (notebook section 12). With 271, 551, 824 and 1,096 training runs, ROC AUC on the next block was 0.526, 0.499, 0.652 and 0.526. More data didn't move the model toward 0.735. A sliding window that trains only on the most recent block did worse, scoring 0.362 on the later runs.

The random cross-validation result is still useful. It shows real signal: every trained model beats the prior baseline, and the random forest's balanced error rate (0.328) matches the published UCI baseline (0.335). We used it to compare model families. As an estimate of deployed performance it's optimistic. It implies catching about half of all failures at a 20% review budget, against a quarter to a third on later runs.

The 0.580 comes with two caveats. The ensemble was tried after the selected model's 0.526 was known (notebook section 10.1), so it's reported as a follow-up and not as the project's headline result. And its 95% interval, like the selected model's, includes 0.5. It's the first candidate to re-test on new data. Marcin's feedback on the feasibility report asked us to investigate this gap between random and chronological validation.

## Repository layout

```
README.md          overview, layout, how to run (this file)
MODEL_CARD.md      model card for the selected model
ARCHITECTURE.md    system diagrams, deployment proposal and next steps

src/               training and evaluation code (held to the code-quality standard)
  secom_utils.py     reusable components: data loading and validation, SensorFilter,
                     model factory, alert rule, metrics, bootstrap intervals
  pipeline.py        training and evaluation pipeline (command line)
configs/
  selected_model.json  the selected model, feature set and hyperparameters
tests/             pytest checks for both modules, run by GitHub Actions on every push

research/          research notebooks (analysis and model selection)
  SECOM_Final.ipynb    full analysis, executed with outputs; imports src/secom_utils.py
  archive/             earlier feasibility and draft notebooks, kept for history

data/              SECOM_data.xlsx and its source note
results/           tables (.csv), figures/ (.png), run_manifest.json, environment.json
                   (results/README.md says which notebook section made each file)
  pipeline/          metrics.json and later_scores.csv written by src/pipeline.py
docs/              feasibility report and final presentation (PDF)
models/            trained model written by the pipeline (not committed; rebuild with the command below)
requirements.txt, pyproject.toml (lint and type-check settings), pytest.ini, .github/workflows/tests.yml, LICENSE (MIT for the code; the data keeps its CC BY 4.0 licence)
```

## How to run

### Training and evaluation

```
pip install -r requirements.txt
python src/pipeline.py train      # fit the selected model on the first 1,096 runs, save models/selected_model.joblib
python src/pipeline.py evaluate   # score the later 471 runs, write results/pipeline/metrics.json and later_scores.csv
python src/pipeline.py all        # both steps
```

The pipeline reads the model, feature set and hyperparameters from `configs/selected_model.json` and the data from `data/SECOM_data.xlsx` (change them with `--config`, `--data`, `--model` and `--out`). It reproduces the project's result exactly: ROC AUC 0.526 on the later runs, with 6 failures caught, 20 missed and 89 false alarms at a 20% review budget. Both steps together take about 20 seconds on a two-core machine.

### Research notebook

```
jupyter notebook research/SECOM_Final.ipynb    # then Run All
```

The notebook holds the full analysis: EDA, the comparison of models and feature sets that chose the configuration, the later-period evaluation, drift, cost and SHAP. It writes every table and figure in `results/`.

On Google Colab, either:

- use the Colab badge at the top (or upload `research/SECOM_Final.ipynb`), put `SECOM_data.xlsx` from `data/` in the Files panel (`/content`), and Run All. The notebook contains an exact copy of `src/secom_utils.py` and writes it next to itself when the `src/` folder is missing; or
- clone the repository and run it from there:

```
!git clone https://github.com/hkthemastermind007/secom-failure-prediction.git
%cd secom-failure-prediction
!pip install -q -r requirements.txt
# open research/SECOM_Final.ipynb and Run All
```

Colab ships its own package versions, so random forest scores can differ slightly from the saved outputs. Install `requirements.txt` and restart the runtime to reproduce them exactly.

Run time depends on the machine and how many CPU cores it has, so allow extra time for a full run of the notebook. All randomness uses seed 42, and the notebook records package versions and the workbook's SHA-256 hash in `results/environment.json`. Results were produced with Python 3.13 and the versions pinned in `requirements.txt`. Other scikit-learn versions can shift random forest scores slightly.

### Tests

```
pip install -r requirements.txt
pytest
```

The 20 tests cover the pipeline and the reusable components:

- the pipeline reproduces the reported result end to end (ROC AUC 0.526; 6 caught, 20 missed, 89 false alarms);
- the chronological split gives 1,096 and 471 runs with 78 and 26 failures, and never puts one timestamp on both sides;
- the sensor filter learns only from training rows;
- the 20% alert rule flags the right number of runs;
- metrics are blank for a model that can't rank;
- every model family fits and scores;
- the workbook loads as documented, and the file lookup prefers the exact name over a renamed download;
- the copy of `secom_utils.py` inside the notebook matches `src/`.

The code in `src/` is fully type-hinted and documented. Two more checks run with the tests:

```
pip install ruff mypy pandas-stubs
ruff check src tests   # style, common bugs, import order, docstrings
mypy                    # type check of src/
```

GitHub Actions runs the lint, the type check and the tests on every push.

## Method in brief

- Preprocessing (fitted on training rows only, inside one scikit-learn Pipeline): drop constant sensors and sensors more than 50% missing, median imputation, optional missing-value indicators, optional removal of near-duplicate sensors (|r| > 0.95), optional ANOVA top-k selection, standardisation for logistic regression.
- Models: dummy baseline, L2 logistic regression, random forest, histogram gradient boosting, and an isolation forest novelty detector. Class weights handle the 6.6% failure rate.
- Evaluation: random stratified 5-fold CV, plus a chronological design. The first 70% of runs (by time) is the development period, split into three expanding windows for tuning and model selection. The final model is refitted on all development runs and scored once on the later 30%.
- Changes from the feasibility plan (notebook section 6): histogram gradient boosting replaces XGBoost/LightGBM (same model family, native missing values, inside the same pipeline); class weights replace SMOTE (no synthetic runs from 78 failures); ANOVA, L1 and mutual-information selection replace Boruta, with PCA kept for exploration; the RBF SVM was not run, to keep model selection from getting noisier.
- Extras: comparison with the published UCI baseline, bootstrap confidence intervals, a selection-stability check, a seed-stability check across ten random seeds, a follow-up soft-voting ensemble with L1 and mutual-information sensor selection, cost-sensitivity analysis and the feasibility business case recomputed, drift diagnostics, a PCA view, an expanding vs sliding retraining experiment, and SHAP explanations.

## Limitations

The later period was examined in an earlier version of this project, so it is a retrospective check, not an untouched hold-out. It contains only 26 failures. Sensors are anonymous and SECOM records no read time per sensor, so whether any warning would come early enough to act on is unknown (section 14.1). Cost figures are illustrative. The ensemble in section 10.1 was added after the later results had been seen and is reported as a follow-up.

## Data

McCann, M. and Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 (licensed CC BY 4.0).
