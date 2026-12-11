"""Render measured JSON results into LaTeX; run from any directory."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report'


# escape special characters so labels print correctly in LaTeX
def escape(value):
    return str(value).replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')


# convert column headings and rows into a LaTeX table
def table(headers, rows):
    return ('\\begin{longtable}{' + 'l' * len(headers) + '}\n\\hline\n' +
            ' & '.join(headers) + r' \\ \hline' + '\n\\endhead\n' +
            '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows) +
            '\n\\hline\n\\end{longtable}\n')


# read saved measurements and write the report tables
def main():
    OUT.mkdir(exist_ok=True)
    records = []
    # load settings, metrics, and class information for each benchmark
    for n in range(1, 11):
        folder = ROOT / 'results' / 'fnn_seed42' / f'benchmark{n}'
        records.append(tuple(json.loads((folder / f'{key}.json').read_text())
                             for key in ('config', 'metrics', 'preprocessing')))
    extra = json.loads((ROOT / 'results' / 'report_experiments.json').read_text())
    sections = []
    sections.append(r'\subsection{Datasets and saved experiment configuration}')
    sections.append(table(['ID', 'Dataset', 'Inputs', 'Classes', 'Fit', 'Val.', 'Test'],
        [[c['benchmark'], escape(c['name']), c['sizes'][0], c['sizes'][-1], c['train_rows'],
          c['validation_rows'], c['test_rows']] for c, m, p in records]))
    sections.append(r'''The saved baseline uses one 32-unit ReLU hidden layer, softmax outputs,
mini-batch SGD, learning rate 0.03, batch size 64, seed 42, at most 200 epochs,
and patience 25. The checkpoint with the lowest validation cross-entropy is restored.
Computation is float64 with float32 input storage. The saved environment is Python
3.12.10, NumPy 2.5.2, Windows 11. The CPU model, installed RAM and effective BLAS
thread count were not recorded for the original run; its timings cannot establish
hardware-independent speed. These are single-seed test results.''')
    sections.append(r'\subsection{Held-out classification results}')
    sections.append(table(['ID', r'Accuracy (\%)', 'Macro-F1', 'Loss', r'Majority (\%)', r'$\Delta$ (pp)'],
        [[c['benchmark'], f"{100*m['accuracy']:.2f}", f"{m['macro_f1']:.4f}", f"{m['loss']:.4f}",
          f"{100*m['majority_baseline']['accuracy']:.2f}",
          f"{100*(m['accuracy']-m['majority_baseline']['accuracy']):+.2f}"] for c, m, p in records]))
    sections.append(r'''The FNN exceeds majority accuracy on eight benchmarks, ties it on cervical
cancer, and falls below it on breast cancer. Wine achieves 36 correct predictions out
of 36 test cases; this small test set does not establish perfect generalization.
Cervical cancer has 93.60\% accuracy but macro-F1 0.4835, while Poker has 56.41\%
accuracy and macro-F1 0.1152. The class-level results below expose the imbalance
hidden by aggregate accuracy. No confidence intervals or significance claims are made.''')
    sections.append(r'\subsection{Execution time and memory storage}')
    sections.append(table(['ID', 'Best/run epochs', 'Prep. (s)', 'Train (s)', 'Test (s)', 'Data (MiB)', 'Model (KiB)'],
        [[c['benchmark'], f"{m['best_epoch']}/{m['epochs_run']}", f"{m['preparation_seconds']:.4f}",
          f"{m['training_seconds']:.4f}", f"{m['test_evaluation_seconds']:.4f}",
          f"{m['data_array_bytes']/2**20:.4f}", f"{m['model_parameter_bytes']/1024:.3f}"] for c, m, p in records]))
    total = sum(m['training_seconds'] for c, m, p in records)
    sections.append(f'Total recorded training time across the ten runs is {total:.4f} seconds. ' + r'''
Training includes epoch-level fitting and validation evaluation, but excludes preparation
and final test evaluation. Times are single wall-clock observations. Data storage sums
the six feature/label arrays; model storage sums weights and biases. These figures
exclude intermediate activations, gradients, interpreter and library overhead, and
are \textbf{not peak process memory}. One MiB is $2^{20}$ bytes; one KiB is $2^{10}$ bytes.''')
    sections.append(r'\subsection{Comparison with a nearest-centroid classifier}')
    sections.append(r'''A second classifier computes each class's mean feature vector from the same
fitting rows and predicts the closest centroid in squared Euclidean distance.
It uses identical seed-42 partitions and fitting-only preprocessing, no class priors,
and batched test evaluation. The new CPU experiments force one BLAS thread.
Timing comparisons to the historical FNN run are descriptive because they were
collected separately. Majority prediction remains an additional baseline.''')
    sections.append(table(['ID', r'FNN acc. (\%)', r'Centroid acc. (\%)', 'Centroid F1', 'Fit (s)', 'Test (s)'],
        [[r['benchmark'], f"{records[i][1]['accuracy']*100:.2f}", f"{r['accuracy']*100:.2f}",
          f"{r['macro_f1']:.4f}", f"{r['fitting_seconds']:.4f}", f"{r['test_seconds']:.4f}"]
         for i, r in enumerate(extra['nearest_centroid'])]))
    wins = sum(m['accuracy'] > r['accuracy'] for (_, m, _), r in zip(records, extra['nearest_centroid']))
    sections.append(f'The FNN has higher test accuracy than nearest centroid on {wins} of ten datasets. '
                    'This comparison supports conclusions about these two implementations and partitions only.')
    sections.append(r'\subsection{Controlled parameter sensitivity on Wine}')
    sections.append(r'''The fitting/validation partition and preprocessing are fixed at split seed 42
(114 fitting and 28 validation examples). Seeds 7, 42, and 123 vary initialization
and batch order only. Each setting retains the 200-epoch limit and patience 25.
Only the indicated parameter differs from the [32], 0.03, 64 reference setting.
The test partition is not evaluated in this sweep. Values show mean and sample
standard deviation across three seeds; they are not confidence intervals.
Validation accuracy has coarse resolution because the validation set is small.''')
    # group repeated seeds that use the same network, rate, and batch size
    grouped = defaultdict(list)
    for r in extra['sensitivity']:
        grouped[(tuple(r['hidden']), r['learning_rate'], r['batch_size'])].append(r)
    rows = []
    # calculate the mean and sample standard deviation across seeds
    for (hidden, rate, batch), runs in grouped.items():
        acc = [r['validation']['accuracy']*100 for r in runs]
        loss = [r['validation']['loss'] for r in runs]
        rows.append(['{' + str(list(hidden)) + '}', rate, batch,
            f'${np.mean(acc):.2f} \\pm {np.std(acc, ddof=1):.2f}$',
            f'${np.mean(loss):.4f} \\pm {np.std(loss, ddof=1):.4f}$',
            f"{np.mean([r['training_seconds'] for r in runs]):.4f}"])
    sections.append(table(['Hidden', 'Rate', 'Batch', r'Val. acc. (\%)', 'Val. loss', 'Mean train (s)'], rows))
    sections.append(r'''This sweep measures sensitivity on one small dataset, not universal optimal
settings. Neither the baseline test scores nor the other nine datasets were retuned.''')
    # save the overall benchmark and parameter-comparison tables
    (OUT / 'results.tex').write_text('\n\n'.join(sections)+'\n', encoding='utf-8')
    detail = []
    # show each dataset separately with class labels and its confusion matrix
    for c, m, p in records:
        detail.append(r'\subsection{' + escape(c['name']) + '}')
        detail.append('Class indices follow this order: ' + ', '.join(f'{i}: {escape(label)}' for i, label in enumerate(p['classes'])) + '.')
        cm = np.array(m['confusion_matrix'])
        detail.append(table(['Class', 'Test support', 'FNN F1', 'Majority F1'],
            [[i, int(cm[i].sum()), f"{v:.4f}", f"{m['majority_baseline']['per_class_f1'][i]:.4f}"]
             for i, v in enumerate(m['per_class_f1'])]))
        detail.append(r'\noindent Confusion matrix (rows actual, columns predicted):')
        detail.append(r'\[\begin{bmatrix}' + '\n' + '\\\\\n'.join(' & '.join(map(str, row)) for row in cm) + '\n' + r'\end{bmatrix}\]')
    (OUT / 'class_results.tex').write_text('\n\n'.join(detail)+'\n', encoding='utf-8')
    # insert the saved XOR and gradient-check measurements into the report
    xor = extra['correctness']['xor']
    grad = extra['correctness']['gradient_check']
    (OUT / 'correctness.tex').write_text(r'''The main network's central finite-difference check uses architecture
$3\to4\to3\to2$, initialization seed 7, five synthetic inputs from generator seed 4,
labels $[0,1,1,0,1]$, and step $10^{-6}$.
''' + f"All {grad['parameters']} weight and bias derivatives were checked; the maximum absolute error was "
        + f"${grad['max_absolute_error']/1e-10:.2f} \\times 10^{{-10}}$.\n\n" + r'''For XOR, a $2\to8\to2$ network (seed 42), full batches of four,
learning rate 0.1 and 1500 epochs predicts $[0,1,1,0]$ for inputs
$(0,0),(0,1),(1,0),(1,1)$, respectively. The fitting accuracy is 100\%
and cross-entropy is ''' + f"{xor['loss']:.6f}. " + r'''The same four rows are intentionally used for fitting
and validation in this correctness example; this is not a generalization estimate.

All 9 remaining repository unit tests passed after removing the optional reference
implementation: four main-network tests and five preprocessing tests. They cover numerical
gradients, XOR fitting, checkpoint round-trip predictions, finite loss/gradients for
extreme logits, validation boundaries, training-only imputation, unseen categories,
official/chronological splits, reproducible stratification, and vowel sequence parsing.
These checks provide evidence of correctness, not a proof for every possible input.
''', encoding='utf-8')


if __name__ == '__main__':
    main()
