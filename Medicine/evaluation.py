"""
evaluation.py - Metricas, evaluacion y visualizacion de resultados.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve, precision_recall_curve)
from typing import List


def binary_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
        "cm": confusion_matrix(y_true, y_pred),
    }


def optimal_threshold(y_true, y_prob):
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p * r / (p + r + 1e-10)
    idx = int(np.argmax(f1))
    return t[idx] if idx < len(t) else 0.5


def format_report(y_true, y_prob, name="Modelo"):
    thr = optimal_threshold(y_true, y_prob)
    m = binary_metrics(y_true, y_prob, thr)
    print(f"\n--- {name} ---")
    print(f"Umbral optimo: {thr:.4f}")
    print(f"Accuracy : {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall   : {m['recall']:.4f}")
    print(f"F1       : {m['f1']:.4f}")
    print(f"ROC-AUC  : {m['auc']:.4f}")
    print(f"Matriz confusion (VP/FP/FN/VN):")
    print(m["cm"])
    return m
