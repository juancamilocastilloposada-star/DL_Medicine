"""
evaluation.py - Metricas, evaluacion y visualizacion de resultados.
El umbral optimo se calcula en VALIDACION y se aplica en PRUEBA.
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
    """Encuentra el umbral que maximiza F1 sobre la curva PR.
    Solo debe usarse sobre el conjunto de VALIDACION."""
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p * r / (p + r + 1e-10)
    idx = int(np.argmax(f1))
    return t[idx] if idx < len(t) else 0.5


def format_report_val(y_val, y_prob_val, y_test=None, y_prob_test=None, name="Modelo"):
    """Reporta metricas calculando el umbral en VALIDACION y evaluando en PRUEBA.
    
    Args:
        y_val, y_prob_val: Para encontrar el umbral optimo
        y_test, y_prob_test: Para evaluar (si son None, evalua en validacion)
    """
    thr = optimal_threshold(y_val, y_prob_val)
    
    # Decidir donde evaluar
    if y_test is not None and y_prob_test is not None:
        y_eval, y_prob_eval = y_test, y_prob_test
        fuente = "PRUEBA"
    else:
        y_eval, y_prob_eval = y_val, y_prob_val
        fuente = "VALIDACION"
    
    m = binary_metrics(y_eval, y_prob_eval, thr)
    print(f"\n--- {name} (umbral optimizado en VAL, evaluado en {fuente}) ---")
    print(f"Umbral optimo (de validacion): {thr:.4f}")
    print(f"Accuracy : {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall   : {m['recall']:.4f}")
    print(f"F1       : {m['f1']:.4f}")
    print(f"ROC-AUC  : {m['auc']:.4f}")
    print(f"Matriz confusion (VP/FP/FN/VN):")
    print(m["cm"])
    return m


def format_report(y_true, y_prob, name="Modelo"):
    """Version original: calcula umbral y evalua sobre los mismos datos.
    Mantenida por compatibilidad, pero usar format_report_val() es mas correcto."""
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
