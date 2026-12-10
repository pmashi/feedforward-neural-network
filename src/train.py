"""Mini-batch SGD with early stopping on validation cross-entropy."""
import time
import numpy as np
from .evaluate import evaluate


def train(model, X, y, X_val, y_val, epochs=200, batch_size=64,
          learning_rate=0.03, patience=25, seed=42):
    rng = np.random.default_rng(seed)
    history, best, stale = [], float("inf"), 0
    best_state, best_epoch = None, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for offset in range(0, len(y), batch_size):
            batch = order[offset:offset + batch_size]
            loss, dw, db = model.loss_and_gradients(X[batch], y[batch])
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; check inputs or reduce learning rate")
            for i in range(len(dw)):
                model.weights[i] -= learning_rate * dw[i]
                model.biases[i] -= learning_rate * db[i]
        training, validation = evaluate(model, X, y), evaluate(model, X_val, y_val)
        history.append({"epoch": epoch, "train_loss": training["loss"],
                        "val_loss": validation["loss"], "train_accuracy": training["accuracy"],
                        "val_accuracy": validation["accuracy"]})
        if validation["loss"] < best - 1e-8:
            best, stale, best_epoch = validation["loss"], 0, epoch
            best_state = ([w.copy() for w in model.weights], [b.copy() for b in model.biases])
        else:
            stale += 1
        if stale >= patience:
            break
    model.weights, model.biases = best_state
    return history, {"best_epoch": best_epoch, "epochs_run": len(history),
                     "training_seconds": time.perf_counter() - start}
