"""Common metrics with fixed label order and honest score semantics."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, average_precision_score


def classification_metrics(y_true, y_pred, labels, *, spam_scores=None):
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    normalized = np.divide(counts, counts.sum(axis=1, keepdims=True), out=np.zeros_like(counts, dtype=float), where=counts.sum(axis=1, keepdims=True) != 0)
    result = {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()), "weighted_f1": float(np.average(f, weights=support)), "labels": list(labels), "per_class": {label: {"precision": float(p[i]), "recall": float(r[i]) if support[i] else None, "f1": float(f[i]) if support[i] else None, "support": int(support[i])} for i, label in enumerate(labels)}, "confusion_matrix": counts.tolist(), "confusion_matrix_normalized": normalized.tolist(), "missing_support": [label for i, label in enumerate(labels) if not support[i]]}
    if list(labels) == ["0", "1"]:
        result["spam_precision"] = float(p[1]); result["spam_recall"] = result["per_class"]["1"]["recall"]; result["spam_f1"] = result["per_class"]["1"]["f1"]
        available = spam_scores is not None and len(set(y_true)) == 2
        binary = np.asarray(y_true) == "1"
        result["roc_auc"] = float(roc_auc_score(binary, spam_scores)) if available else None
        result["average_precision"] = float(average_precision_score(binary, spam_scores)) if available else None
    return result
