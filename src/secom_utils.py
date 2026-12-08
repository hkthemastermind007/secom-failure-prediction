"""Shared helpers for the SECOM failure-risk project.

Everything that learns from data (filtering, imputation, scaling, feature
selection, the classifier) lives inside one scikit-learn Pipeline, so it is
refitted on each training split and never sees validation or later rows.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import mannwhitneyu
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SENSORS = [f'Sensor_{i}' for i in range(1, 591)]
WORKBOOK_NAME = 'SECOM_data.xlsx'

# Folders searched for the workbook when no path is given: the working folder,
# the repository's data/ folder (from the root or from research/), and the
# Files panel of a Google Colab session.
COLAB_FOLDERS = (Path('/content'), Path('/content/sample_data'))

# Default hyperparameters. The notebook tunes the ones listed in PARAM_GRID
# on the development windows and passes the winners back in through `params`.
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    'Logistic regression': {'C': 0.01},
    'Random forest': {'min_samples_leaf': 3, 'max_features': 'sqrt'},
    'Hist gradient boosting': {'learning_rate': 0.05, 'max_leaf_nodes': 15},
}
PARAM_GRID: dict[str, list[dict[str, Any]]] = {
    'Logistic regression': [{'C': c} for c in (0.001, 0.01, 0.1)],
    'Random forest': [{'min_samples_leaf': leaf, 'max_features': 'sqrt'}
                      for leaf in (1, 3, 10)],
    'Hist gradient boosting': [{'learning_rate': 0.05, 'max_leaf_nodes': n}
                               for n in (7, 15)],
}
FEATURE_SETS = ['cleaned', 'correlation_filtered', 'top_10', 'top_20', 'top_25',
                'top_40', 'top_49', 'cleaned_missingness',
                'correlation_filtered_missingness', 'relaxed_missingness']


def find_workbook(data_path: str | Path | None = None) -> Path:
    """Return the path of the SECOM workbook.

    An explicit `data_path` wins. Otherwise the working folder, data/ and
    ../data/ are searched, then the Colab Files panel. In each folder the exact
    name SECOM_data.xlsx is preferred; a renamed browser download such as
    "SECOM_data (1).xlsx" is accepted as a fallback.
    """
    if data_path:
        return Path(data_path)
    folders = (Path.cwd(), Path.cwd() / 'data', Path.cwd().parent / 'data', *COLAB_FOLDERS)
    for folder in folders:
        if (folder / WORKBOOK_NAME).exists():
            return folder / WORKBOOK_NAME
        copies = sorted(folder.glob('SECOM_data (*).xlsx')) if folder.is_dir() else []
        if copies:
            return copies[0]
    raise FileNotFoundError(f'Put {WORKBOOK_NAME} in data/ (or the notebook '
                            'folder, or /content on Colab).')


def load_secom(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load and validate the workbook, sorted by time.

    Returns the full frame `d`, the 590 sensor columns `S` (in Sensor_1..590
    order) and the target `y` (1 = failed line test, 0 = pass).
    """
    d = pd.read_excel(path, sheet_name='SECOM')
    if d['Label'].isna().any() or not set(d['Label'].unique()) <= {-1, 1}:
        raise ValueError('Expected complete Label values of -1 (pass) or +1 (fail).')
    d['Timestamp'] = pd.to_datetime(d['Timestamp'], errors='raise')
    d = d.sort_values('Timestamp', kind='stable').reset_index(drop=True)
    S = d.filter(regex=r'^Sensor_\d+$').apply(pd.to_numeric, errors='raise')
    if set(S.columns) != set(SENSORS):
        raise ValueError('Expected Sensor_1 through Sensor_590.')
    S = S[SENSORS]
    if np.isinf(S.to_numpy(dtype=float)).any():
        raise ValueError('Resolve infinite values first.')
    y = (d['Label'] == 1).astype(int)
    return d, S, y


class SensorFilter(BaseEstimator, TransformerMixin):
    """Drop sensors that are mostly missing, constant or highly correlated.

    All three rules are learned from the training rows only.

    max_missing: largest allowed fraction of missing readings.
    corr_threshold: if set, drop the later sensor of any pair whose absolute
        Pearson correlation exceeds it.
    """

    def __init__(self, max_missing: float = 0.5, corr_threshold: float | None = None) -> None:
        """Store the filter settings (scikit-learn convention: no work here)."""
        self.max_missing = max_missing
        self.corr_threshold = corr_threshold

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> SensorFilter:
        """Learn which sensors to keep from the training rows `X`."""
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        keep = (X.isna().mean() <= self.max_missing) & (X.nunique(dropna=True) > 1)
        self.columns_ = X.columns[keep].tolist()
        if self.corr_threshold is not None:
            corr = X[self.columns_].corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
            remove = set(upper.columns[(upper > self.corr_threshold).any()])
            self.columns_ = [c for c in self.columns_ if c not in remove]
        if not self.columns_:
            raise ValueError('No usable training sensors remain.')
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Keep only the sensors chosen in `fit`, in the same order."""
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return the names of the kept sensors."""
        return np.asarray(self.columns_, dtype=object)


class NoveltyScorer(BaseEstimator, ClassifierMixin):
    """Isolation forest fitted on passing runs only.

    predict_proba returns an anomaly score in column 1 (higher = more unusual).
    It is a ranking score, not a calibrated probability; every metric used in
    the notebook depends only on the ranking.
    """

    def __init__(self, n_estimators: int = 300, random_state: int = SEED) -> None:
        """Store the forest settings (scikit-learn convention: no work here)."""
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> NoveltyScorer:
        """Fit the isolation forest on the passing runs (y == 0) only."""
        X, y = np.asarray(X), np.asarray(y)
        self.forest_ = IsolationForest(n_estimators=self.n_estimators,
                                       random_state=self.random_state)
        self.forest_.fit(X[y == 0])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Return [-score, score], where score is higher for more unusual runs."""
        score = -self.forest_.score_samples(np.asarray(X))
        return np.c_[-score, score]


def make_model(name: str, feature_set: str = 'cleaned',
               params: dict[str, Any] | None = None) -> Pipeline:
    """Build an unfitted pipeline for one model family and feature set.

    feature_set:
      cleaned                     sensors <= 50% missing, not constant
      correlation_filtered        cleaned, then |r| > 0.95 duplicates removed
      top_k                       cleaned, then the k best ANOVA F-scores
      *_missingness               adds a 0/1 "was missing" column per sensor
      relaxed_missingness         sensors up to 90% missing, with indicators
    """
    relaxed = feature_set == 'relaxed_missingness'
    indicators = feature_set.endswith('_missingness')
    corr = 0.95 if feature_set.startswith('correlation_filtered') else None
    top_k = int(feature_set.split('_')[1]) if feature_set.startswith('top_') else None
    params = {**DEFAULT_PARAMS.get(name, {}), **(params or {})}

    steps = [('filter', SensorFilter(max_missing=0.9 if relaxed else 0.5,
                                     corr_threshold=corr))]
    native_nan = name == 'Hist gradient boosting' and top_k is None and not indicators
    if not native_nan:
        steps.append(('imputer', SimpleImputer(strategy='median',
                                               add_indicator=indicators)))
    if name in ('Logistic regression', 'Isolation forest'):
        steps.append(('scale', StandardScaler()))
    if top_k:
        steps.append(('select', SelectKBest(f_classif, k=top_k)))

    if name == 'Dummy (prior)':
        estimator = DummyClassifier(strategy='prior')
    elif name == 'Logistic regression':
        estimator = LogisticRegression(class_weight='balanced', max_iter=5000,
                                       random_state=SEED, **params)
    elif name == 'Random forest':
        estimator = RandomForestClassifier(n_estimators=500,
                                           class_weight='balanced_subsample',
                                           random_state=SEED, n_jobs=-1, **params)
    elif name == 'Hist gradient boosting':
        estimator = HistGradientBoostingClassifier(
            max_iter=200, l2_regularization=1.0, class_weight='balanced',
            early_stopping=False, random_state=SEED, **params)
    elif name == 'Isolation forest':
        estimator = NoveltyScorer()
    else:
        raise ValueError(f'Unknown model: {name}')
    return Pipeline(steps + [('model', estimator)])


def failure_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Score for the failure class (column of class 1)."""
    fail = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(X)[:, fail]


def selected_names(model: Pipeline) -> np.ndarray:
    """Names of the columns that actually reach the classifier."""
    names = model.named_steps['filter'].get_feature_names_out()
    if 'imputer' in model.named_steps:
        names = model.named_steps['imputer'].get_feature_names_out(names)
    if 'select' in model.named_steps:
        names = names[model.named_steps['select'].get_support()]
    return np.asarray(names, dtype=object)


def feature_counts(model: Pipeline) -> dict[str, int]:
    """Count unique sensors, total model inputs and missingness indicators."""
    names = selected_names(model).tolist()
    return {'Sensors_used': len({n.removeprefix('missingindicator_') for n in names}),
            'Model_inputs': len(names),
            'Missingness_indicators': sum(n.startswith('missingindicator_') for n in names)}


def batch_alerts(p: ArrayLike, fraction: float = 0.20, strict: bool = False) -> np.ndarray:
    """Flag the highest-scored fraction of a batch for review.

    The default rounds the count up (ceil), as in the earlier notebook: 95 of
    471 later runs. strict=True rounds down so the rate never exceeds the
    budget: 94 of 471. Ties are broken by record order (stable sort).
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or not 0 <= fraction <= 1:
        raise ValueError('Expected finite 1-D scores and a fraction in [0, 1].')
    rounding = np.floor if strict else np.ceil
    k = int(rounding(len(p) * fraction))
    flags = np.zeros(len(p), dtype=int)
    flags[np.argsort(-p, kind='stable')[:k]] = 1
    return flags


def metrics(yt: ArrayLike, p: ArrayLike, flags: ArrayLike) -> dict[str, float]:
    """Ranking metrics from scores `p` plus alert metrics from 0/1 `flags`."""
    yt, p, flags = np.asarray(yt), np.asarray(p), np.asarray(flags)
    tn, fp, fn, tp = confusion_matrix(yt, flags, labels=[0, 1]).ravel()
    both = len(np.unique(yt)) == 2
    if np.ptp(p) == 0:
        # Constant scores (the dummy baseline) can't rank runs: any alert set
        # would just follow record order, so alert metrics are left blank.
        # Random review of a fraction f catches f of failures on average.
        tn = fp = fn = tp = np.nan
    return {'ROC_AUC': roc_auc_score(yt, p) if both else np.nan,
            'Average_precision': average_precision_score(yt, p) if yt.sum() else np.nan,
            'Precision': np.nan if np.isnan(tp) else precision_score(yt, flags, zero_division=0),
            'Recall': np.nan if np.isnan(tp) else recall_score(yt, flags, zero_division=0),
            'F2': np.nan if np.isnan(tp) else fbeta_score(yt, flags, beta=2, zero_division=0),
            'Alert_rate': float(np.mean(flags)), 'TN': tn, 'FP': fp, 'FN': fn,
            'TP': tp, 'Prevalence': float(np.mean(yt))}


def penalty(yt: ArrayLike, flags: ArrayLike, missed: float, false_alert: float,
            review: float) -> float:
    """Hypothetical cost: each miss, each false alert, and review of any alert."""
    tn, fp, fn, tp = confusion_matrix(yt, flags, labels=[0, 1]).ravel()
    return missed * fn + false_alert * fp + review * (tp + fp)


def auc_p_value(yt: ArrayLike, p: ArrayLike) -> float:
    """Two-sided Mann-Whitney p-value for ROC AUC differing from 0.5."""
    yt, p = np.asarray(yt), np.asarray(p)
    return mannwhitneyu(p[yt == 1], p[yt == 0], alternative='two-sided').pvalue


def bootstrap_ci(yt: ArrayLike, p: ArrayLike, flags: ArrayLike, n_boot: int = 2000,
                 seed: int = SEED) -> pd.DataFrame:
    """Stratified bootstrap 95% intervals for AUC, AP, recall and precision.

    Failures and passes are resampled separately so every replicate keeps
    the same number of failures. Alert flags stay attached to their runs.
    """
    yt, p, flags = np.asarray(yt), np.asarray(p), np.asarray(flags)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    rows = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        rows.append({'ROC_AUC': roc_auc_score(yt[idx], p[idx]),
                     'Average_precision': average_precision_score(yt[idx], p[idx]),
                     'Recall': recall_score(yt[idx], flags[idx], zero_division=0),
                     'Precision': precision_score(yt[idx], flags[idx], zero_division=0)})
    boot = pd.DataFrame(rows)
    if np.ptp(p) == 0:  # constant scores: alert metrics undefined (see metrics)
        boot[['Recall', 'Precision']] = np.nan
    return boot.quantile([0.025, 0.975]).T.rename(columns={0.025: 'CI_low',
                                                          0.975: 'CI_high'})
