"""Streaming metrics. Rows=ground truth, columns=prediction; Unknown is scored."""
import numpy as np

from . import CLASSES


def confusion_matrix(target, pred, valid=None):
    target, pred = np.asarray(target), np.asarray(pred)
    if target.shape != pred.shape:
        raise ValueError("Prediction and target shapes differ")
    mask = (target >= 0) & (target < 5) & (pred >= 0) & (pred < 5)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    return np.bincount(5 * target[mask].astype(np.int64) + pred[mask].astype(np.int64), minlength=25).reshape(5, 5)


def safe_ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=np.asarray(b) > 0)


def finite(value):
    return None if not np.isfinite(value) else float(value)


def summarize(cm):
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)
    truth, predicted = cm.sum(1), cm.sum(0)
    union = truth + predicted - tp
    iou = safe_ratio(tp, union)
    f1 = safe_ratio(2 * tp, truth + predicted)
    precision = safe_ratio(tp, predicted)
    recall = safe_ratio(tp, truth)
    def mean(v):
        return finite(np.nanmean(v)) if np.isfinite(v).any() else None
    return {
        "mIoU": mean(iou), "macro_F1": mean(f1), "macro_Dice": mean(f1),
        "pixel_accuracy": finite(np.trace(cm) / cm.sum()) if cm.sum() else None,
        "per_class": {name: {"IoU": finite(iou[i]), "precision": finite(precision[i]),
                             "recall": finite(recall[i]), "F1": finite(f1[i]), "Dice": finite(f1[i]),
                             "support_pixels": int(truth[i])} for i, name in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
        "convention": "rows=true, columns=predicted; absent-both classes excluded from macro averages; undefined ratios=null",
    }


class BinaryPR:
    """Bounded-memory histogram approximation to a pixel precision-recall curve."""
    def __init__(self, bins=1000):
        self.bins = bins
        self.positive = np.zeros(bins, np.int64)
        self.negative = np.zeros(bins, np.int64)

    def update(self, score, target):
        idx = np.minimum((np.clip(score, 0, 1) * (self.bins - 1)).astype(int), self.bins - 1)
        self.positive += np.bincount(idx[target].ravel(), minlength=self.bins)
        self.negative += np.bincount(idx[~target].ravel(), minlength=self.bins)

    def result(self):
        tp = self.positive[::-1].cumsum()
        fp = self.negative[::-1].cumsum()
        precision = np.divide(tp, tp + fp, out=np.ones_like(tp, dtype=float), where=(tp + fp) > 0)
        recall = tp / max(1, int(self.positive.sum()))
        ap = float(np.sum(np.diff(np.r_[0, recall]) * precision)) if self.positive.sum() else None
        return {"approximate_average_precision": ap, "bins": self.bins,
                "threshold": np.linspace(1, 0, self.bins).tolist(),
                "precision": precision.tolist(), "recall": recall.tolist()}
