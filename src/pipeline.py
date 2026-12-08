"""Training and evaluation pipeline for the selected SECOM model.

Reproduces the project's final model without the research notebook:

    python src/pipeline.py train      # fit on the development runs, save the model
    python src/pipeline.py evaluate   # score the later runs, write metrics
    python src/pipeline.py all        # both

The model, its feature set and its hyperparameters come from
configs/selected_model.json. All preprocessing lives inside the scikit-learn
Pipeline built by secom_utils.make_model, so it is fitted on the development
runs only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.pipeline import Pipeline

from secom_utils import (
    SEED,
    auc_p_value,
    batch_alerts,
    bootstrap_ci,
    failure_scores,
    feature_counts,
    find_workbook,
    load_secom,
    make_model,
    metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs' / 'selected_model.json'
DEFAULT_MODEL = ROOT / 'models' / 'selected_model.joblib'
DEFAULT_OUT = ROOT / 'results' / 'pipeline'


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the model configuration (model family, feature set, hyperparameters)."""
    return json.loads(Path(path).read_text())


def chronological_split(timestamps: ArrayLike,
                        development_fraction: float = 0.70) -> tuple[np.ndarray, np.ndarray]:
    """Split time-sorted runs into development and later positions.

    The cut is moved forward past any runs that share the cut timestamp, so no
    timestamp appears on both sides.
    """
    timestamps = pd.Series(timestamps).reset_index(drop=True)
    if not timestamps.is_monotonic_increasing:
        raise ValueError('Runs must be sorted by timestamp (load_secom does this).')
    cut = int(development_fraction * len(timestamps))
    while cut < len(timestamps) and timestamps.iloc[cut] == timestamps.iloc[cut - 1]:
        cut += 1
    return np.arange(cut), np.arange(cut, len(timestamps))


def load_data(data_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load the workbook: all runs `d`, the 590 sensors `S` and labels `y`."""
    d, S, y = load_secom(find_workbook(data_path))
    return d, S, y


def train(config: dict[str, Any], data_path: str | Path | None = None,
          model_path: str | Path = DEFAULT_MODEL) -> tuple[Pipeline, dict[str, Any]]:
    """Fit the configured model on the development runs and save it."""
    d, S, y = load_data(data_path)
    dev, _ = chronological_split(d['Timestamp'], config['development_fraction'])
    model = make_model(config['model'], config['feature_set'], config['params'])
    model.fit(S.iloc[dev], y.iloc[dev])
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    summary = {'model': config['model'], 'feature_set': config['feature_set'],
               'params': config['params'], 'seed': SEED, 'training_runs': int(len(dev)),
               'training_failures': int(y.iloc[dev].sum()),
               'training_period': [str(d['Timestamp'].iloc[dev].min()),
                                   str(d['Timestamp'].iloc[dev].max())],
               **feature_counts(model)}
    print(f"Trained {config['model']} / {config['feature_set']} on {len(dev)} development runs "
          f"({summary['training_failures']} failures); saved to {model_path}")
    return model, summary


def _plain_number(value: Any) -> float | int:
    """Convert a NumPy number to a plain float or int for JSON."""
    return float(value) if isinstance(value, (float, np.floating)) else int(value)


def review_needed(y_true: ArrayLike, scores: ArrayLike, target_recall: float) -> float:
    """Smallest share of runs to review, highest scores first, to reach target recall."""
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind='stable')
    caught = np.cumsum(np.asarray(y_true)[order])
    needed = np.ceil(target_recall * np.sum(y_true))
    return float((np.searchsorted(caught, needed) + 1) / len(scores))


def evaluate(config: dict[str, Any], data_path: str | Path | None = None,
             model_path: str | Path = DEFAULT_MODEL,
             out_dir: str | Path = DEFAULT_OUT) -> dict[str, Any]:
    """Score the later runs with the saved model and write metrics and scores."""
    d, S, y = load_data(data_path)
    _, later = chronological_split(d['Timestamp'], config['development_fraction'])
    model = joblib.load(model_path)
    y_later = y.iloc[later].to_numpy()
    scores = failure_scores(model, S.iloc[later])
    flags = batch_alerts(scores, config['review_fraction'])
    result = metrics(y_later, scores, flags)
    ci = bootstrap_ci(y_later, scores, flags)
    auc_low, auc_high = ci.loc['ROC_AUC', ['CI_low', 'CI_high']].to_numpy(dtype=float)
    report = {
        'evaluation_runs': int(len(later)),
        'evaluation_failures': int(y_later.sum()),
        'evaluation_period': [str(d['Timestamp'].iloc[later].min()),
                              str(d['Timestamp'].iloc[later].max())],
        'review_fraction': config['review_fraction'],
        **{k: _plain_number(v) for k, v in result.items()},
        'ROC_AUC_95CI': [float(auc_low), float(auc_high)],
        'ROC_AUC_p_value': float(auc_p_value(y_later, scores)),
        'Random_review_AP': float(y_later.mean()),
        'Random_review_recall': config['review_fraction'],
        'Review_needed_for_target_recall': review_needed(y_later, scores, config['target_recall']),
        'Target_recall': config['target_recall'],
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    pd.DataFrame({'Run': d['Run'].iloc[later].to_numpy(),
                  'Timestamp': d['Timestamp'].iloc[later].to_numpy(),
                  'Failed': y_later, 'Failure_score': scores, 'Alert': flags}
                 ).to_csv(out_dir / 'later_scores.csv', index=False)
    print(f"Later runs: {report['evaluation_runs']} ({report['evaluation_failures']} failures). "
          f"ROC AUC {report['ROC_AUC']:.3f} (95% CI {report['ROC_AUC_95CI'][0]:.2f} to "
          f"{report['ROC_AUC_95CI'][1]:.2f}), AP {report['Average_precision']:.3f} "
          f"vs {report['Random_review_AP']:.3f} for random review. "
          f"Reviewing {config['review_fraction']:.0%}: {report['TP']} caught, "
          f"{report['FN']} missed, {report['FP']} false alarms. Written to {out_dir}")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the requested step or steps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('step', choices=['train', 'evaluate', 'all'])
    parser.add_argument('--config', default=DEFAULT_CONFIG, help='model configuration JSON')
    parser.add_argument('--data', default=None, help='path to SECOM_data.xlsx (default: data/)')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='where to save or load the model')
    parser.add_argument('--out', default=DEFAULT_OUT, help='folder for metrics and scores')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.step in ('train', 'all'):
        train(config, args.data, args.model)
    if args.step in ('evaluate', 'all'):
        evaluate(config, args.data, args.model, args.out)


if __name__ == '__main__':
    main()
