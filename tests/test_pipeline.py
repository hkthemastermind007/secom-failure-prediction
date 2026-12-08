"""Checks on the training and evaluation pipeline (src/pipeline.py)."""
import json

import numpy as np
import pandas as pd
import pytest

import pipeline


def test_chronological_split_keeps_tied_timestamps_together():
    t = pd.to_datetime(['2008-07-01', '2008-07-02', '2008-07-03', '2008-07-03',
                        '2008-07-04', '2008-07-05'])
    dev, later = pipeline.chronological_split(t, development_fraction=0.5)
    assert dev.tolist() == [0, 1, 2, 3]          # the cut moves past the shared 07-03
    assert later.tolist() == [4, 5]


def test_chronological_split_rejects_unsorted_runs():
    t = pd.to_datetime(['2008-07-02', '2008-07-01'])
    with pytest.raises(ValueError):
        pipeline.chronological_split(t)


def test_review_needed():
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert pipeline.review_needed(y, p, 1.0) == 0.6   # both failures are in the top 3 of 5


def test_split_on_secom_matches_the_project():
    d, _, y = pipeline.load_data(pipeline.ROOT / 'data' / 'SECOM_data.xlsx')
    dev, later = pipeline.chronological_split(d['Timestamp'])
    assert (len(dev), len(later)) == (1096, 471)
    assert (int(y.iloc[dev].sum()), int(y.iloc[later].sum())) == (78, 26)
    assert d['Timestamp'].iloc[dev].max() < d['Timestamp'].iloc[later].min()


def test_pipeline_reproduces_the_reported_result(tmp_path):
    """End to end: train on development runs, evaluate on later runs."""
    config = pipeline.load_config()
    data = pipeline.ROOT / 'data' / 'SECOM_data.xlsx'
    pipeline.train(config, data, tmp_path / 'model.joblib')
    report = pipeline.evaluate(config, data, tmp_path / 'model.joblib', tmp_path / 'out')
    assert report['ROC_AUC'] == pytest.approx(0.526, abs=0.001)
    assert (report['TP'], report['FN'], report['FP']) == (6, 20, 89)
    saved = json.loads((tmp_path / 'out' / 'metrics.json').read_text())
    assert saved['TP'] == 6
