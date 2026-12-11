"""Preserve saved test partitions; refit preprocessing without validation leakage."""
import json
import numpy as np
from scripts.process_benchmarks import load_dataset, encode_features


# separate fitting and validation rows from the saved training partition
def validation_split(indices, labels, fraction, seed, groups=None, chronological=False):
    rng = np.random.default_rng(seed)
    # keep earlier rows for fitting and later rows for validation
    if chronological:
        cut = max(1, min(len(indices) - 1, int(len(indices) * (1 - fraction))))
        return indices[:cut], indices[cut:]
    # split by subject so one person does not appear in both sets
    if groups is not None:
        unique = rng.permutation(np.unique(groups[indices]))
        count = max(1, min(len(unique) - 1, round(len(unique) * fraction)))
        mask = np.isin(groups[indices], unique[:count])
        return indices[~mask], indices[mask]
    fitting, validation = [], []
    # split each class separately and keep singleton classes in fitting
    for label in np.unique(labels[indices]):
        rows = rng.permutation(indices[labels[indices] == label])
        count = min(len(rows) - 1, max(1, round(len(rows) * fraction))) if len(rows) > 1 else 0
        validation.extend(rows[:count])
        fitting.extend(rows[count:])
    return rng.permutation(fitting).astype(int), rng.permutation(validation).astype(int)


# return the fitting, validation, and test arrays for one benchmark
def prepare(root, number, seed=42, validation_fraction=0.2):
    folder = root / "data" / "processed" / f"benchmark{number}"
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    # Reuse exact outer partitions, not newly randomized train/test splits.
    with np.load(folder / "dataset.npz", allow_pickle=False) as saved:
        outer_train, test = saved["train_indices"], saved["test_indices"]
        expected_train, expected_test = saved["y_train"], saved["y_test"]
    # read raw features again so validation rows do not affect preprocessing
    raw = load_dataset(number, root / "data" / "raw", [20, 100, 200])
    # convert the original labels to the same class indices as the saved data
    lookup = {label: i for i, label in enumerate(metadata["classes"])}
    y = np.asarray([lookup[str(label)] for label in raw.y], dtype=np.int64)
    # check that the raw labels still match the saved row ordering
    if not (np.array_equal(y[outer_train], expected_train) and np.array_equal(y[test], expected_test)):
        raise ValueError("Raw labels no longer match saved data; check preprocessing settings")
    fitting, validation = validation_split(outer_train, y, validation_fraction, seed,
                                            raw.groups, raw.chronological)
    if not len(validation) or set(y[fitting]) != set(range(len(lookup))):
        raise ValueError("Validation split must leave all classes in fitting data")
    # join validation and test rows only to apply the same transformations
    held = np.concatenate((validation, test))
    X_fit, X_held, features, transforms = encode_features(
        raw.X, raw.features, raw.categorical, fitting, held)
    # select numeric columns; one-hot columns do not need standardization
    numeric_names = {t["feature"] for t in transforms if t["kind"] == "numeric"}
    numeric = np.asarray([name in numeric_names for name in features])
    # obtain means and standard deviations from fitting rows only
    mean, scale = np.zeros(len(features)), np.ones(len(features))
    mean[numeric] = X_fit[:, numeric].mean(axis=0, dtype=np.float64)
    scale[numeric] = X_fit[:, numeric].std(axis=0, dtype=np.float64)
    # avoid division by zero for constant or nearly constant features
    scale[scale < 1e-12] = 1
    # apply (value - mean) / standard deviation and store float32 inputs
    X_fit = ((X_fit - mean) / scale).astype(np.float32)
    X_held = ((X_held - mean) / scale).astype(np.float32)
    # split the transformed held-out rows back into validation and test
    n = len(validation)
    # record the feature order and transformations needed for future predictions
    preprocessing = {"feature_names": features, "transformations": transforms,
                     "mean": mean.tolist(), "scale": scale.tolist(),
                     "classes": metadata["classes"], "notes": metadata["notes"],
                     "validation_split": "group" if raw.groups is not None else
                         "chronological" if raw.chronological else "stratified"}
    return ((X_fit, y[fitting], X_held[:n], y[validation], X_held[n:], y[test]),
            preprocessing, {"train_indices": fitting, "validation_indices": validation,
                            "test_indices": test}, metadata["name"])
