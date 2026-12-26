"""Detection and counting metrics (IoU 0.4, one-to-one matching)."""
import numpy as np


def match(pred, scores, truth, thr=0.4):
    used, pairs = np.zeros(len(truth), bool), []
    for i in np.argsort(-scores):
        if len(truth) == 0:
            break
        lt = np.maximum(pred[i, :2], truth[:, :2])
        rb = np.minimum(pred[i, 2:], truth[:, 2:])
        inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
        union = (np.prod(pred[i, 2:] - pred[i, :2])
                 + np.prod(truth[:, 2:] - truth[:, :2], axis=1) - inter)
        iou = np.where(used, -1, inter / np.maximum(union, 1e-9))
        j = int(iou.argmax())
        if iou[j] >= thr:
            used[j] = True
            pairs.append((i, j))
    return pairs


def summarize(results):
    """results: list of (matched, predicted, labelled), one per image."""
    r = np.array(results, float)
    tp, pred, true = r.sum(axis=0)
    err = r[:, 1] - r[:, 2]
    return {"precision": tp / max(pred, 1), "recall": tp / max(true, 1),
            "f1": 2 * tp / max(pred + true, 1),
            "count_MAE": float(np.abs(err).mean()),
            "count_RMSE": float(np.sqrt((err ** 2).mean()))}
