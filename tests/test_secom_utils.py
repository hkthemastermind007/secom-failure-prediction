"""Checks on the helper module that the notebook's results depend on.

Run from the repository root with:  pytest
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import secom_utils as su

ROOT = Path(__file__).resolve().parents[1]


def sensor_frame(n=60, seed=0):
    """Small synthetic frame: 8 sensors, 20% failures, one real signal."""
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 5 == 0).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f'Sensor_{i}' for i in range(1, 9)])
    X['Sensor_1'] += 2.0 * y
    return X, pd.Series(y)


def test_notebook_copy_matches_module():
    """The notebook carries a copy of secom_utils.py for Colab; it must not drift."""
    nb = json.loads((ROOT / 'research' / 'SECOM_Final.ipynb').read_text())
    code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    copy = re.search(r"SECOM_UTILS_SOURCE = r'''(.*?)'''", code, re.S).group(1)
    assert copy == (ROOT / 'src' / 'secom_utils.py').read_text()


def test_sensor_filter_uses_training_rows_only():
    train = pd.DataFrame({'A': [1.0, 1.0, 1.0, 1.0],          # constant in training
                          'B': [np.nan, np.nan, np.nan, 2.0],  # 75% missing in training
                          'C': [1.0, 2.0, 3.0, 4.0]})
    later = pd.DataFrame({'A': [5.0, 9.0], 'B': [1.0, 2.0], 'C': [7.0, 8.0]})
    f = su.SensorFilter(max_missing=0.5).fit(train)
    assert f.columns_ == ['C']
    # Later rows where A varies and B is complete must not bring them back.
    assert list(f.transform(later).columns) == ['C']


def test_sensor_filter_drops_later_sensor_of_correlated_pair():
    X = pd.DataFrame({'A': [1.0, 2.0, 3.0, 4.0, 5.0],
                      'B': [2.0, 4.1, 6.0, 8.2, 10.0],   # near copy of A
                      'C': [5.0, 1.0, 4.0, 2.0, 3.0]})
    f = su.SensorFilter(corr_threshold=0.95).fit(X)
    assert f.columns_ == ['A', 'C']


def test_batch_alerts_review_budget():
    p = np.linspace(0, 1, 471)
    assert su.batch_alerts(p).sum() == 95                 # ceil(0.2 * 471)
    assert su.batch_alerts(p, strict=True).sum() == 94    # floor never exceeds the budget
    assert su.batch_alerts(p)[-95:].all()                  # the highest scores are flagged


def test_batch_alerts_rejects_bad_input():
    with pytest.raises(ValueError):
        su.batch_alerts([0.1, np.nan, 0.3])
    with pytest.raises(ValueError):
        su.batch_alerts([0.1, 0.2], fraction=1.5)


def test_metrics_blank_alert_scores_for_constant_scores():
    y = np.array([0, 0, 0, 1, 1])
    m = su.metrics(y, np.full(5, 0.3), su.batch_alerts(np.full(5, 0.3)))
    assert m['ROC_AUC'] == 0.5
    assert np.isnan(m['Recall']) and np.isnan(m['Precision'])


def test_metrics_perfect_ranking():
    y = np.array([0, 0, 0, 0, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    m = su.metrics(y, p, su.batch_alerts(p))
    assert m['ROC_AUC'] == 1.0 and m['Recall'] == 1.0 and m['TP'] == 1


@pytest.mark.parametrize('name,feature_set', [
    ('Logistic regression', 'cleaned'),
    ('Random forest', 'correlation_filtered'),
    ('Hist gradient boosting', 'cleaned'),
    ('Hist gradient boosting', 'top_5'),
    ('Isolation forest', 'cleaned'),
])
def test_models_fit_and_score(name, feature_set):
    X, y = sensor_frame()
    X.iloc[::7, 2] = np.nan  # some missing readings, as in SECOM
    model = su.make_model(name, feature_set).fit(X, y)
    p = su.failure_scores(model, X)
    assert p.shape == (len(X),) and np.isfinite(p).all()


def test_bootstrap_ci_brackets_the_estimate():
    X, y = sensor_frame(n=200)
    p = X['Sensor_1'].to_numpy()
    ci = su.bootstrap_ci(y, p, su.batch_alerts(p), n_boot=200)
    auc = su.metrics(y, p, su.batch_alerts(p))['ROC_AUC']
    assert ci.loc['ROC_AUC', 'CI_low'] <= auc <= ci.loc['ROC_AUC', 'CI_high']


def test_workbook_loads_as_documented():
    d, S, y = su.load_secom(ROOT / 'data' / 'SECOM_data.xlsx')
    assert S.shape == (1567, 590)
    assert int(y.sum()) == 104
    assert d['Timestamp'].is_monotonic_increasing


def test_find_workbook_prefers_exact_name_then_renamed_download(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(su, 'COLAB_FOLDERS', ())
    with pytest.raises(FileNotFoundError):
        su.find_workbook()
    (tmp_path / 'SECOM_data (1).xlsx').touch()
    assert su.find_workbook().name == 'SECOM_data (1).xlsx'
    (tmp_path / 'SECOM_data.xlsx').touch()
    assert su.find_workbook().name == 'SECOM_data.xlsx'
    assert su.find_workbook('elsewhere.xlsx') == Path('elsewhere.xlsx')
