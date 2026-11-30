"""Fixed source-only threshold fitting and classification."""
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_curve

def fit_fixed(groups):
    checked = []
    for g in groups:
        s = np.asarray(g['scores'], np.float64)
        y = np.asarray(g['y'], np.int64)
        name = str(g['instrument'])
        if s.ndim != 1 or len(s) != len(y) or (not np.isfinite(s).all()) or (set(np.unique(y)) != {0, 1}) or (not name):
            raise ValueError('Invalid source group')
        checked.append((name, s, y))
    if not checked:
        raise ValueError('No source groups')
    scores = np.concatenate([x[1] for x in checked])
    y = np.concatenate([x[2] for x in checked])
    inst = np.concatenate([np.repeat(x[0], len(x[2])) for x in checked])
    counts = defaultdict(int)
    for name, label in zip(inst, y):
        counts[name, int(label)] += 1
    weights = np.asarray([1.0 / counts[name, int(label)] for name, label in zip(inst, y)], np.float64)
    fpr, tpr, thresholds = roc_curve(y, scores, sample_weight=weights, drop_intermediate=False)
    j = tpr - fpr
    best = np.max(j)
    tied = np.flatnonzero(j == best)
    c = float(np.max(thresholds[tied]))
    return {'c': c, 'macro_balanced_accuracy': float((best + 1) / 2), 'tie_rule': 'highest_threshold', 'n_source_instruments': len(np.unique(inst))}

def classify(logits, calibration):
    if calibration.get('format') != 'loio_fixed_threshold_v1':
        raise ValueError('Unsupported calibration')
    values = np.asarray(logits, np.float32).astype(np.float64)
    scale = calibration['source_scale']
    good = float(scale['good_median'])
    gap = float(scale['bad_minus_good_gap'])
    c = float(calibration['source_threshold']['c'])
    if values.ndim != 1 or not len(values) or (not np.isfinite(values).all()) or (not np.isfinite(good)) or (not np.isfinite(gap)) or (gap <= 0):
        raise ValueError('Invalid logits or source scale')
    standardized = (values - good) / gap
    pred = (standardized >= c).astype(np.int64)
    native = good + gap * c
    return (float(native), pred, {'rule': 'fixed', 'threshold_standardized': c, 'target_labels_used': False, 'target_distribution_used': False})
