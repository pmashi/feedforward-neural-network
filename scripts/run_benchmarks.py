"""Train a fresh NumPy FNN per dataset and save reproducible experiment artifacts."""
import os
# Avoid thread startup overhead for these small matrix multiplications.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.data import prepare
from src.network import NeuralNetwork
from src.train import train
from src.evaluate import evaluate, confusion_metrics


# save settings or measurements in a readable JSON file
def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


# save all test predictions using the original class labels
def save_predictions(path, model, X, y, classes, test_indices):
    """Stream every test prediction to CSV without holding all scores in memory."""
    # create a new file and refuse to overwrite existing predictions
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_row", "source_row", "predicted_class", "actual_class",
                         "predicted_probability", "correct"])
        for start in range(0, len(y), 4096):
            log_probs, _ = model.forward(X[start:start + 4096])
            predictions = log_probs.argmax(axis=1)
            for offset, prediction in enumerate(predictions):
                row = start + offset
                # save row numbers, class labels, predicted-class probability, and correctness
                writer.writerow([row + 1, int(test_indices[row]), classes[prediction],
                                 classes[y[row]], float(np.exp(log_probs[offset, prediction])),
                                 bool(prediction == y[row])])


# print a small preview of predictions in the terminal
def print_predictions(model, X, y, classes, test_indices, count):
    """Show original class labels for a bounded preview of held-out predictions."""
    count = min(count, len(y))
    if count == 0:
        return
    print(f"\nFirst {count} of {len(y):,} test predictions (saved test order):")
    width = max(len("Predicted"), len("Actual"), *(len(str(c)) for c in classes))
    print(f"{'Test row':>8}  {'Source row':>10}  {'Predicted':<{width}}  "
          f"{'Actual':<{width}}  {'Probability':>11}  Result")
    # Bound temporary arrays even when a large preview is requested.
    for start in range(0, count, 4096):
        log_probs, _ = model.forward(X[start:min(start + 4096, count)])
        predictions = log_probs.argmax(axis=1)
        for offset, prediction in enumerate(predictions):
            row = start + offset
            # convert the selected log-probability back to a probability
            probability = np.exp(log_probs[offset, prediction])
            print(f"{row + 1:>8}  {int(test_indices[row]):>10}  "
                  f"{str(classes[prediction]):<{width}}  {str(classes[y[row]]):<{width}}  "
                  f"{probability:>10.2%}  {'correct' if prediction == y[row] else 'incorrect'}")
    print("Source row is the zero-based saved dataset index. Probability is the model's")
    print("softmax score for its predicted class, not a guarantee of correctness.\n", flush=True)


# read settings, run each benchmark, and save the results
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=int, nargs="+", choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument("--hidden", type=int, nargs="+", default=[32])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--prediction-rows", type=int, default=10,
                        help="Print the first N test predictions per benchmark (default: 10; 0 hides them)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "fnn_seed42")
    # check the command-line values before starting an experiment
    args = parser.parse_args()
    if args.prediction_rows < 0:
        parser.error("--prediction-rows must be nonnegative")
    if min(args.hidden + [args.epochs, args.batch_size, args.patience]) < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 < args.validation_fraction < 1:
        parser.error("Sizes, epochs, patience and learning rate must be positive; validation fraction must be in (0,1)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for number in sorted(set(args.benchmarks)):
        destination = args.output_dir / f"benchmark{number}"
        # keep previous experiments safe by requiring a new output folder
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}; select a new --output-dir")
        print(f"benchmark{number}: preparing data...", flush=True)
        start = time.perf_counter()
        # prepare features, labels, transformations, and split indices
        arrays, preprocessing, splits, name = prepare(ROOT, number, args.seed, args.validation_fraction)
        X, y, Xv, yv, Xt, yt = arrays
        preparation_seconds = time.perf_counter() - start
        # create fresh weights with the correct input width and class count
        model = NeuralNetwork([X.shape[1], *args.hidden, len(preprocessing["classes"])], args.seed)
        # train on fitting rows and select weights using validation loss
        history, timings = train(model, X, y, Xv, yv, args.epochs, args.batch_size,
                                  args.learning_rate, args.patience, args.seed)
        start = time.perf_counter()
        # evaluate the selected model on the full test set
        metrics = evaluate(model, Xt, yt)
        metrics["test_evaluation_seconds"] = time.perf_counter() - start
        # compare against always predicting the most common fitting label
        majority = int(np.bincount(y).argmax())
        cm = np.zeros((model.sizes[-1], model.sizes[-1]), dtype=np.int64)
        cm[:, majority] = np.bincount(yt, minlength=model.sizes[-1])
        metrics.update(timings)
        metrics.update({"preparation_seconds": preparation_seconds,
                        "majority_baseline": confusion_metrics(cm),
                        "data_array_bytes": sum(a.nbytes for a in arrays),
                        "model_parameter_bytes": sum(a.nbytes for a in model.weights + model.biases),
                        "memory_note": "Array storage only; not peak process memory"})
        # save the selected model and the information needed to reproduce its inputs
        destination.mkdir()
        model.save(destination / "model.npz")
        np.savez_compressed(destination / "splits.npz", **splits)
        write_json(destination / "preprocessing.json", preprocessing)
        write_json(destination / "metrics.json", metrics)
        config = {**vars(args), "output_dir": str(args.output_dir), "benchmark": number,
                  "name": name, "sizes": model.sizes, "numpy": np.__version__,
                  "python": platform.python_version(), "platform": platform.platform(),
                  "train_rows": len(y), "validation_rows": len(yv), "test_rows": len(yt),
                  "optimizer": "mini-batch SGD", "dtype": "float64 computation, float32 input storage"}
        write_json(destination / "config.json", config)
        # save one row per epoch for checking how training progressed
        with (destination / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        prediction_path = destination / "predictions.csv"
        save_predictions(prediction_path, model, Xt, yt, preprocessing["classes"],
                         splits["test_indices"])
        # collect the main scores across all completed benchmarks
        summary.append({"benchmark": number, "name": name, "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "baseline_accuracy": metrics["majority_baseline"]["accuracy"],
                        **timings})
        write_json(args.output_dir / "summary.json", summary)
        print(f"benchmark{number}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}, "
              f"best epoch={timings['best_epoch']}, training={timings['training_seconds']:.2f}s", flush=True)
        print(f"{name}: {np.trace(metrics['confusion_matrix']):,}/{len(yt):,} test examples correct "
              f"({metrics['accuracy']:.2%}).")
        print_predictions(model, Xt, yt, preprocessing["classes"], splits["test_indices"],
                          args.prediction_rows)
        print(f"All {len(yt):,} test predictions saved to {prediction_path}", flush=True)


if __name__ == "__main__":
    main()
