# /home/a/PycharmProjects/crpc/util/metrics.py
# ======================================
# util/metrics.py
# ======================================
import numpy as np

def accuracy_binary(y_true, y_pred):
    return (y_true == y_pred).mean()

def f1_score_binary(y_true, y_pred):
    """
    Very simple binary F1.
    y_pred, y_true expected as 0/1 np arrays.
    """
    eps = 1e-9
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return f1
