"""Batched evaluation, including metrics for imbalanced classes."""
import numpy as np


# calculate loss and prediction scores without updating the network
def evaluate(model, X, y, batch_size=4096):
    k = model.sizes[-1]
    # rows are actual classes and columns are predicted classes
    confusion = np.zeros((k, k), dtype=np.int64)
    loss = 0.0
    # evaluate in batches so large test sets do not need one large forward pass
    for start in range(0, len(y), batch_size):
        labels = y[start:start + batch_size]
        log_probs, _ = model.forward(X[start:start + batch_size])
        # add the negative log-probabilities of the correct labels
        loss -= log_probs[np.arange(len(labels)), labels].sum()
        # count every actual/predicted pair, including repeated pairs in a batch
        np.add.at(confusion, (labels, log_probs.argmax(axis=1)), 1)
    # divide total loss by sample count to obtain mean cross-entropy
    return {"loss": float(loss / len(y)), **confusion_metrics(confusion)}


# calculate accuracy and F1 scores from the confusion matrix
def confusion_metrics(confusion):
    # diagonal entries count correct predictions for each class
    tp = np.diag(confusion)
    # actual count plus predicted count is the denominator for class F1
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    # use F1 = 2 * correct / denominator; use zero when denominator is zero
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator != 0)
    # accuracy weights samples equally; macro-F1 weights classes equally
    return {"accuracy": float(tp.sum() / confusion.sum()),
            "macro_f1": float(f1.mean()), "per_class_f1": f1.tolist(),
            "confusion_matrix": confusion.tolist()}
