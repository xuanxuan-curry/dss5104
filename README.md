# Tox21 Molecular Property Prediction

This project implements the assignment in `question.pdf`:

- Classical baseline with RDKit Morgan fingerprints
- Graph neural network for molecular property prediction
- Random split vs. scaffold split comparison
- Multi-seed evaluation with ROC-AUC and PR-AUC
- GNN ablations on depth, pooling, atom features, and fingerprint fusion
- Automatic PDF report generation

## Project Structure

- `src/`: reusable code for data loading, featurization, metrics, models, and training
- `scripts/run_all.py`: runs all experiments and writes `outputs/results.json`
- `scripts/build_report.py`: creates figures and `reports/tox21_report.pdf`
- `scripts/build_code_overview.py`: creates `reports/code_overview_submission.pdf`
- `data/`: downloaded Tox21 dataset
- `outputs/`: experiment summaries
- `figures/`: generated plots
- `reports/`: final PDF reports

## Environment

Install dependencies:

```powershell
python -m pip install --target .deps -r requirements.txt
```

Run experiments:

```powershell
python scripts/run_all.py
```

Build the report:

```powershell
python scripts/build_report.py
```

Build the short code overview PDF:

```powershell
python scripts/build_code_overview.py
```

## Notes

- The code masks missing labels during training and evaluation.
- The report generator includes a placeholder note for the GitHub repository link because pushing to GitHub requires your account credentials.
- If CUDA is available, PyTorch will use it automatically; otherwise the scripts run on CPU.
