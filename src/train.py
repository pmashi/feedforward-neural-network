"""Mini-batch SGD with early stopping on validation cross-entropy."""
import time
import numpy as np
from .evaluate import evaluate


# train the network and keep the best validation checkpoint
# learning rate can be customized 
def train(model, X, y, X_val, y_val, epochs=200, batch_size=64,
          learning_rate=0.03, patience=25, seed=42):
    rng = np.random.default_rng(seed)
    # store epoch results, lowest validation loss, and epochs without improvement
    history, best, stale = [], float("inf"), 0

    best_state, best_epoch = None, 0
    start = time.perf_counter()
    
    for epoch in range(1, epochs + 1):
        # shuffle row indices so features and labels stay together
        order = rng.permutation(len(y))
        # train in batches for speed and memory use purposes 
        for offset in range(0, len(y), batch_size):
            batch = order[offset:offset + batch_size]
            # get the loss and all gradients for this batch
            loss, dw, db = model.loss_and_gradients(X[batch], y[batch])
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; check inputs or reduce learning rate")
            # gradient descent
            for i in range(len(dw)):
                model.weights[i] -= learning_rate * dw[i]
                model.biases[i] -= learning_rate * db[i]
        
        # measure both sets after the updates; validation does not change weights
        training, validation = evaluate(model, X, y), evaluate(model, X_val, y_val)
        history.append({"epoch": epoch, "train_loss": training["loss"],
                        "val_loss": validation["loss"], "train_accuracy": training["accuracy"],
                        "val_accuracy": validation["accuracy"]})

        # convergence criterion
        # count number of epochs without enough validation loss of 1e-8 
        if validation["loss"] < best - 1e-8:
            best, stale, best_epoch = validation["loss"], 0, epoch
            # copy the best parameters so later updates do not change this checkpoint
            best_state = ([w.copy() for w in model.weights], [b.copy() for b in model.biases])
        else:
            stale += 1
        # stop after enough epochs without a better validation loss
        if stale >= patience:
            break
    # restore best state
    model.weights, model.biases = best_state
    return history, {"best_epoch": best_epoch, "epochs_run": len(history),
                     "training_seconds": time.perf_counter() - start}
