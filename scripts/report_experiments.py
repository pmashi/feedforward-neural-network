"""Reproducible supplementary CPU experiments for the report (no test-set tuning)."""
import os
# use one numerical-library thread for these supplementary experiments
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import prepare
from src.network import NeuralNetwork
from src.train import train
from src.evaluate import evaluate, confusion_metrics


# run classifier comparisons, parameter experiments, and correctness checks
def main():
    destination = ROOT / 'results' / 'report_experiments.json'
    # do not replace the measurements already used in the report
    if destination.exists():
        raise FileExistsError(destination)
    result = {'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                              'platform': platform.platform(), 'threads': 1},
              'nearest_centroid': [], 'sensitivity': [], 'correctness': {}}
    for number in range(1, 11):
        (X, y, Xv, yv, Xt, yt), prep, _, name = prepare(ROOT, number)
        k = len(prep['classes'])
        start = time.perf_counter()
        # obtain the mean feature vector for each class from fitting rows
        centers = np.stack([X[y == c].mean(axis=0, dtype=np.float64) for c in range(k)])
        fitting_seconds = time.perf_counter() - start
        start = time.perf_counter()
        # collect nearest-centroid predictions in a confusion matrix
        cm = np.zeros((k, k), dtype=np.int64)
        for offset in range(0, len(yt), 4096):
            batch = Xt[offset:offset + 4096].astype(np.float64)
            # Squared Euclidean distance; shared row norms cancel in argmin.
            predictions = (np.sum(centers**2, axis=1) - 2 * batch @ centers.T).argmin(axis=1)
            np.add.at(cm, (yt[offset:offset + 4096], predictions), 1)
        result['nearest_centroid'].append({'benchmark': number, 'name': name,
            **confusion_metrics(cm), 'fitting_seconds': fitting_seconds,
            'test_seconds': time.perf_counter() - start})
        print('centroid', number, flush=True)
        if number == 9:
            # Fixed fitting/validation partition; seeds vary initialization and batch order only.
            settings = [([32], .03, 64), ([8], .03, 64), ([64], .03, 64),
                        ([32, 16], .03, 64), ([32], .003, 64), ([32], .3, 64),
                        ([32], .03, 16), ([32], .03, 128)]
            # change one setting from the baseline and repeat with three seeds
            for hidden, rate, batch in settings:
                for seed in (7, 42, 123):
                    model = NeuralNetwork([X.shape[1], *hidden, k], seed)
                    _, timing = train(model, X, y, Xv, yv, epochs=200, batch_size=batch,
                                      learning_rate=rate, patience=25, seed=seed)
                    # record validation results; do not use test scores to choose parameters
                    result['sensitivity'].append({'hidden': hidden, 'learning_rate': rate,
                        'batch_size': batch, 'seed': seed, **timing,
                        'validation': evaluate(model, Xv, yv)})
    # check that a small hidden-layer network can learn XOR
    X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([0, 1, 1, 0])
    model = NeuralNetwork([2, 8, 2])
    _, timing = train(model, X, y, X, y, epochs=1500, batch_size=4,
                      learning_rate=.1, patience=1500)
    result['correctness']['xor'] = {**evaluate(model, X, y), 'predictions': model.predict(X).tolist(), **timing}
    # use a small network to compare analytical and numerical gradients
    model = NeuralNetwork([3, 4, 3, 2], seed=7)
    X = np.random.default_rng(4).normal(size=(5, 3))
    y = np.array([0, 1, 1, 0, 1])
    _, dw, db = model.loss_and_gradients(X, y)
    errors = []
    for p, gradient in zip(model.weights + model.biases, dw + db):
        for index in np.ndindex(p.shape):
            initial = p[index]
            # perturb one parameter in both directions to estimate the loss derivative
            p[index] = initial + 1e-6
            plus = model.loss_and_gradients(X, y)[0]
            p[index] = initial - 1e-6
            minus = model.loss_and_gradients(X, y)[0]
            # restore the parameter before checking the next one
            p[index] = initial
            errors.append(abs(float(gradient[index]) - (plus - minus) / 2e-6))
    result['correctness']['gradient_check'] = {'parameters': len(errors), 'max_absolute_error': max(errors), 'epsilon': 1e-6}
    # save the measurements and environment information for the report
    destination.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
