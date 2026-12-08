# Model card: SECOM line-test failure ranker

This card describes the model the project selected: a random forest on the cleaned SECOM sensors. It follows the MEC E 594 model card template, which is based on Mitchell et al. (2019). Every number comes from `results/` and can be reproduced with `python src/pipeline.py all` (see the README).

## Model Details

- Model name: SECOM line-test failure ranker (random forest, cleaned sensors).
- Model version: 1.0. The configuration is in `configs/selected_model.json`, and the training code is `src/pipeline.py` with `src/secom_utils.py`.
- Model type: binary classification (fail or pass at the in-house line test). It is used as a ranking model: runs are sorted by their failure score, and the top 20% of each batch are flagged for review.
- Developers: MEC E 594 Group 4, University of Alberta: Harshit Kanwar, Purvang Mistry, Balaji Mohan and Yiwei Peng.
- Release date: December 2026 (course final project).

## Intended Use

- Primary use: rank semiconductor production runs by risk of failing the line test, so a quality or process engineer can spend a limited review budget on the riskiest runs first.
- Intended users: process and quality engineers in the fab that produced the data, who can check a flagged run (extra inspection, a re-test hold, a look at tool logs).
- Out-of-scope use cases:
  - Scrapping, holding or re-routing lots automatically. About 15 of every 16 alerts on later runs are false alarms.
  - Promising early warning before costly process steps. SECOM does not record when each sensor is read, so an alert may come too late to act on (notebook section 14.1).
  - Other fabs, products, tools or sensor sets without retraining and re-evaluation.
  - Reading the score as a probability. Class weighting shifts the scores, and only their ranking is used.

## Model/Data Description

- Data used: the UCI SECOM dataset (McCann and Johnston, 2008; CC BY 4.0), with 1,567 production runs from 19 July to 17 October 2008. Each run has 590 anonymous sensor readings, a timestamp and a pass/fail label. 104 runs (6.6%) failed.
  - Development set: the first 1,096 runs by time (19 July to 26 September 2008), with 78 failures. Used for model selection, tuning and the final fit.
  - Later evaluation set: the last 471 runs (26 September to 17 October 2008), with 26 failures. Used to estimate performance over time.
  - Preprocessing, fitted on development runs only: drop sensors that are constant or more than 50% missing, then fill the remaining gaps with each sensor's development median.
  - Known biases: one fab over three months; anonymous sensors with no units, process step or read time; one coarse pass/fail label (three groups of runs with the same timestamp have conflicting labels); heavy class imbalance; and drift between the development and later periods. The failure rate falls from 7.1% to 5.5%, 60 sensors shift distribution (Kolmogorov-Smirnov statistic above 0.3), and a block of 20 sensors changes its missing-value pattern.
- Features: 444 numeric sensor readings remain after preprocessing. The most influential is Sensor_60: its mean absolute SHAP value on later runs is 4.4 times that of the next sensor (Sensor_34), and it also ranks first in the per-sensor Mann-Whitney tests. What any sensor physically measures is unknown.
- Model architecture: a scikit-learn Pipeline with three steps.
  1. `SensorFilter(max_missing=0.5)`
  2. `SimpleImputer(strategy='median')`
  3. `RandomForestClassifier(n_estimators=500, min_samples_leaf=1, max_features='sqrt', class_weight='balanced_subsample', random_state=42)`

## Training and Evaluation

- Training procedure:
  - Five model families were compared on ten feature sets, from 10 to 460 sensors: a dummy baseline, logistic regression, random forest, histogram gradient boosting and an isolation forest.
  - The development data was split into three expanding time windows. Each configuration was trained on the earlier part of a window and validated on the next block.
  - The configuration with the highest mean average precision across the windows was selected. `min_samples_leaf` was tuned the same way (1, 3 or 10).
  - The selected pipeline was then refitted on all 1,096 development runs.
  - Environment: Python 3.13, scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5. Training takes about 20 seconds on two CPU cores.
- Evaluation metrics:
  - ROC AUC: ranking quality; 0.5 is chance.
  - Average precision (AP): read against the failure rate, which is what random ranking scores.
  - Recall, precision and F2 when the top 20% of runs are reviewed.
  - Stratified bootstrap 95% intervals and a Mann-Whitney p-value for AUC.

| Evaluation | ROC AUC | AP | Recall at 20% review | Precision at 20% review |
|---|---|---|---|---|
| Random 5-fold cross-validation, default settings (optimistic, see README) | 0.735 ± 0.019 | 0.182 | 0.48 | 0.16 |
| Later 471 runs (chronological hold-out) | 0.526, 95% CI 0.42 to 0.63, p = 0.65 | 0.063 (failure rate 0.055) | 0.23 (6 of 26) | 0.063 (6 of 95 alerts) |

On the later runs, reviewing the top 20% catches 6 failures, misses 20 and raises 89 false alarms. Catching 60% of failures would mean reviewing 52% of runs. The target set before modelling, 60% recall at 20% review, is not met.

![Selected model on the later 471 runs: ROC and precision-recall curves, confusion matrix at a 20% review budget, and cumulative gain against random review](results/figures/later_evaluation.png)

![Random cross-validation: ROC and precision-recall curves for each model family](results/figures/random_cv_curves.png)

![SHAP summary for the selected model on 80 later runs: Sensor_60 has the largest effect](results/figures/shap_selected_beeswarm.png)

- Baseline comparison:

| Model on the later 471 runs | ROC AUC | Failures caught at 20% review |
|---|---|---|
| Dummy (prior) or random review | 0.500 | about 5 of 26 on average |
| Isolation forest (unsupervised) | 0.482 | 3 |
| Logistic regression | 0.589 | 6 |
| Histogram gradient boosting | 0.526 | 5 |
| Selected random forest | 0.526 | 6 |
| Random forest on correlation-filtered sensors (development runner-up) | 0.625 | 11 |
| Soft-voting ensemble of the top 3 (follow-up, chosen after the later results were seen) | 0.580 | 8 |

Under random cross-validation, the random forest's balanced error rate (0.328) matches the published UCI baseline (0.335; kernel ridge on 40 features). On later runs, the development rankings don't carry over: the runner-up does better than the selected model, and retraining with ten random seeds moves the selected model's later AUC between 0.49 and 0.60.

## Ethical Considerations

- Fairness and bias: the data holds no personal information, so fairness between groups of people doesn't apply. The bias that matters here is in the data: one fab, one period and drifting sensors. A model trained on it can look reliable and still be wrong for a later period. Mitigations are the chronological evaluation, disclosure of every follow-up tried after seeing results, and the drift analysis in notebook section 12.
- Privacy: no individuals are in the training data. The sensor data is the fab's proprietary process information. The UCI release is anonymised, and a deployed model should stay inside the company.
- Security:
  - The saved model (`models/selected_model.joblib`) is a pickle, and loading a pickle can run code. Only load model files you built yourself.
  - The model trusts its labels. Mislabelled or tampered training runs would shift the ranking, so labels should be confirmed by engineers before retraining.
  - A deployed model could leak information about the process (which sensors drive failures). Access should be limited to the fab.

## Limitations and Recommendations

- Known limitations:
  - On later runs the model ranks failures at about chance level: the AUC interval includes 0.5.
  - The later set has only 26 failures, so each caught failure moves recall by almost 4 points.
  - The later period was examined in an earlier draft of the project, so it is a retrospective check, not an untouched test set.
  - Performance depends on the random seed about as much as on the choice of model.
  - Sensor read times are unknown, so there is no guarantee an alert arrives before the costly steps.
  - Scores are not calibrated probabilities.
- Recommendations for use:
  - Use alerts only to prioritise human review, with the run's SHAP explanation attached. Never act on a score automatically.
  - Retrain on schedule with labels confirmed by engineers, and judge each retrained model on runs that come after its training data, never on shuffled folds.
  - Watch Sensor_60, the sensors that drift and the missing-value pattern, and re-check the model after any process or logging change.
  - Before claiming early warning, confirm when Sensor_60 and the other top sensors are read, then retrain using only sensors read before the decision point (ARCHITECTURE.md, next steps).
  - Re-test the soft-voting ensemble on new data. It is the strongest candidate to replace this model.

## Additional Information

- References:
  - McCann, M. and Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
  - Mitchell, M. et al. (2019). Model Cards for Model Reporting. FAT* 2019. https://arxiv.org/abs/1810.03993
  - Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32.
  - Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825-2830.
  - Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
  - Full analysis: `research/SECOM_Final.ipynb`. Deployment view: `ARCHITECTURE.md`.
- License: code under the MIT License (`LICENSE`). The SECOM data is CC BY 4.0, from the UCI Machine Learning Repository.
- Contact information: open an issue at https://github.com/hkthemastermind007/secom-failure-prediction/issues, or contact Group 4 (MEC E 594, University of Alberta, Fall 2026).
