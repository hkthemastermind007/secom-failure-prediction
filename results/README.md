# Results

Everything here is written by the last cell of `notebooks/SECOM_Final.ipynb` (section 16). Rerunning the notebook overwrites these files. Section numbers below refer to the notebook.

## Tables (.csv)

| File | Section | What it holds |
|---|---|---|
| `data_quality.csv` | 4 | Sensor counts after each cleaning rule, on the whole dataset |
| `missing_cutoffs.csv` | 4 | Sensors kept at different missing-value cutoffs |
| `monthly_failure_rates.csv` | 4.2 | Runs, failures and failure rate per month |
| `exploratory_sensor_tests.csv` | 4.4 | Mann-Whitney test per sensor, with Benjamini-Hochberg q-values |
| `random_cv_folds.csv` | 6 | Each model's scores on each random 5-fold split |
| `random_cv_summary.csv` | 6 | Mean and SD of those scores per model |
| `uci_comparison.csv` | 6.1 | Balanced error rate against the published UCI baseline |
| `tuning.csv` | 7 | Hyperparameter grid scored on the development windows |
| `development_windows.csv` | 8 | Every model and feature set on every development window |
| `development_comparison.csv` | 8 | Mean development scores, used to select the model |
| `feature_set_map.csv` | 8.1 | Each feature set's rule, sensor count and the experiments that use it |
| `later_results.csv` | 9 | All configurations scored on the later 471 runs |
| `later_bootstrap_ci.csv` | 9 | Bootstrap 95% intervals for the selected model on the later runs |
| `selected_model_later_scores.csv` | 9 | Per-run failure score and 20% alert flag for the selected model |
| `false_alarms_misses_by_month.csv` | 9.1 | Caught failures, misses and false alarms by month |
| `selection_stability.csv` | 10 | Development score against later AP and AUC for each configuration |
| `follow_up_ensemble_selection.csv` | 10.1 | Ensemble, L1 and mutual-information follow-ups |
| `seed_stability.csv` | 10.2 | The top two forests rerun with ten random seeds |
| `cost_sensitivity.csv` | 11 | Total cost of each review policy under different cost assumptions |
| `budget_sensitivity.csv` | 11 | Recall and precision at different review fractions |
| `business_case.csv` | 11.1 | The feasibility report's business case recomputed with the results |
| `missingness_changes.csv` | 12 | Sensors whose missing rate changes between periods |
| `distribution_drift.csv` | 12 | Kolmogorov-Smirnov drift statistic per sensor |
| `window_experiment.csv` | 12 | All-history against recent-only training windows |
| `shap_selected.csv` | 13 | Mean absolute SHAP value per sensor, selected model |
| `shap_compact.csv` | 13 | Mean absolute SHAP value per sensor, 10-sensor model |

## Run records

- `run_manifest.json`: the selected and compact models, tuned settings and the exact sensors used.
- `environment.json`: Python and package versions, and the SHA-256 hash of the data file.

## Figures (figures/)

| File | Section |
|---|---|
| `eda_class_and_missingness.png` | 4: class balance and missing values |
| `eda_weekly_failure_rate.png` | 4.2: failure rate over time |
| `eda_missingness_over_time.png` | 4.3: missingness changes over time |
| `eda_top_sensors_by_class.png` | 4.4: sensors that best separate failures from passes |
| `eda_pca.png` | 4.6: PCA view and the high-risk run group |
| `random_cv_curves.png` | 6: ROC and precision-recall curves, random cross-validation |
| `later_evaluation.png` | 9: selected model on the later runs |
| `selection_stability.png` | 10: development against later scores |
| `drift_top_sensors.png` | 12: sensors with the largest drift |
| `shap_selected_beeswarm.png` | 13: SHAP summary, selected model |
| `shap_compact_beeswarm.png` | 13: SHAP summary, 10-sensor model |
| `shap_caught_failure.png`, `shap_missed_failure.png`, `shap_false_alert.png` | 13: SHAP explanations for single runs |
