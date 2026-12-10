# Feedforward neural network

A Python/NumPy classifier with manual backpropagation and mini-batch SGD, evaluated
on ten datasets. The project includes tests, saved results, and a LaTeX report.

Requires Python 3.10+ and NumPy. Report compilation requires MiKTeX (or another
LaTeX distribution) with `pdflatex` on PATH. The supplied data is ready to use.

## Windows 11: PowerShell

Replace the example path with your repository location. Run setup once; the
commands use the virtual environment directly without activation.

```powershell
cd "C:\path\to\feedforward-neural-network"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_benchmarks.py --output-dir results/my_run
```

Compile and open the report:

```powershell
cd report
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
Start-Process .\report.pdf
cd ..
```

## Windows 11: Command Prompt (CMD)

```cmd
cd /d "C:\path\to\feedforward-neural-network"
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/run_benchmarks.py --output-dir results/my_run
```

Compile and open the report:

```cmd
cd report
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
start "" "report.pdf"
cd ..
```

## Tests and results

Run these commands from the repository root in either shell:

```text
.\.venv\Scripts\python.exe -m unittest discover -s test -v
.\.venv\Scripts\python.exe -m unittest discover -s scripts -p "test_*.py" -v
```

Choose a **new output directory for each run**; existing benchmark folders are not
overwritten. Each folder under `results/my_run/` contains metrics, a trained model,
training history, and `predictions.csv` with every test prediction. The terminal
shows the first ten predictions per dataset.

For a quick Wine-only run, add `--benchmarks 9`. Use `--prediction-rows 36` to print
all Wine test predictions. New runs do not automatically replace the report's saved
results. See [scripts/README.md](scripts/README.md) for data-preparation details.
