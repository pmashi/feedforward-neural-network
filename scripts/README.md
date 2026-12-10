# Data preparation and report scripts

Run commands from the repository root using the virtual environment described in
[the main README](../README.md). Existing data is already prepared; normal training
does not require rerunning preprocessing.

## Prepare data (optional)

```text
.\.venv\Scripts\python.exe scripts/process_benchmarks.py
```

Reads `data/raw/benchmark1/` through `benchmark10/` and writes `dataset.npz`
(arrays, labels, and source-row indices) and `metadata.json` (features, classes,
transformations, and split details) under `data/processed/`.
**Rerunning replaces processed outputs.** Use `--benchmarks 1 6 10` to select datasets
or `--output-dir PATH` for a separate preprocessing output.

Categorical features are one-hot encoded with a missing/unknown column. Missing
numeric values use training medians, or zero for an entirely missing training
column. This script does not scale features. For FNN training, `src/data.py`
reuses the saved partitions, creates a validation subset, and refits encoding,
imputation, and numeric standardization on fitting rows only.

## Dataset choices

| Benchmark | Target and preparation | Split |
| --- | --- | --- |
| 1: Breast cancer | Recurrence; all nine predictors treated as categorical | Stratified 80/20 |
| 2: Cervical cancer | Biopsy; excludes other screening outcomes and all four Dx columns | Stratified 80/20 |
| 3: Computer hardware | Adapted PRP classes: <=20, (20,100], (100,200], >200; six hardware predictors only | Stratified 80/20 |
| 4: Contraceptive method choice | Original method class; categorical demographic codes one-hot encoded | Stratified 80/20 |
| 5: Human activity recognition | Activity; supplied 561 engineered features; subject IDs stored separately | Official 7,352/2,947 |
| 6: Japanese vowels | Speaker; mean/std/min/max for each of 12 coefficients plus frame count, one row per utterance | Official 270/370 |
| 7: Poker hand | Original hand class; suits one-hot encoded, ranks numeric | Official 25,010/1,000,000 |
| 8: Steel industry | Load_Type; timestamp removed; calendar categories encoded | Chronological 80/20 |
| 9: Wine | Cultivar; 13 numeric predictors | Stratified 80/20 |
| 10: Wine quality | Original quality score as class; red and white combined with color feature | Stratified 80/20 |


Hardware's fixed PRP bands adapt a regression task to classification. Vowel summaries
discard temporal order, and Steel predicts same-time load type rather than future
load. Official splits are preserved; stratified splits retain singleton classes in
training. Original duplicates remain and may cross random partition boundaries.
The original HAR ZIP is retained in `data/raw/benchmark5/`.

Keep the saved splits and default hardware thresholds `[20, 100, 200]` for the FNN
experiments. `src/data.py` checks that raw labels match the saved labels. Changing
preprocessing settings requires checking this compatibility before training.

## Supplementary experiments and report tables

```text
.\.venv\Scripts\python.exe scripts/report_experiments.py
.\.venv\Scripts\python.exe scripts/build_report_tables.py
```

The first command runs nearest-centroid comparisons, the Wine parameter sweep,
and correctness examples. It refuses to overwrite the existing
`results/report_experiments.json`; the measurements are already supplied.
The second command regenerates the report's three included `.tex` files from
`results/fnn_seed42/` and `results/report_experiments.json`. It does not train models
or incorporate a new benchmark run automatically. See the main README for tests,
training, prediction exports, and PDF compilation.
