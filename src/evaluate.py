"""Batched evaluation, including metrics for imbalanced classes."""
import numpy as np


def evaluate(model, X, y, batch_size=4096):
    k = model.sizes[-1]
    confusion = np.zeros((k, k), dtype=np.int64)
    loss = 0.0
    for start in range(0, len(y), batch_size):
        labels = y[start:start + batch_size]
        log_probs, _ = model.forward(X[start:start + batch_size])
        loss -= log_probs[np.arange(len(labels)), labels].sum()
        np.add.at(confusion, (labels, log_probs.argmax(axis=1)), 1)
    return {"loss": float(loss / len(y)), **confusion_metrics(confusion)}


def confusion_metrics(confusion):
    tp = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator != 0)
    return {"accuracy": float(tp.sum() / confusion.sum()),
            "macro_f1": float(f1.mean()), "per_class_f1": f1.tolist(),
            "confusion_matrix": confusion.tolist()}
