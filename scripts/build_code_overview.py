from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEPS = ROOT / ".deps"
if DEPS.exists():
    sys.path.append(str(DEPS))

from src.config import OUTPUT_DIR, REPORT_DIR
from src.utils import load_json


def add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    fig.text(0.08, 0.95, title, fontsize=18, fontweight="bold", va="top")
    y = 0.90
    for line in lines:
        wrapped = textwrap.wrap(line, width=92) or [""]
        for chunk in wrapped:
            fig.text(0.08, y, chunk, fontsize=10.5, va="top")
            y -= 0.026
        y -= 0.008
    pdf.savefig(fig)
    plt.close(fig)


def _summary_line(results: dict, family: str, split_name: str) -> str:
    summary = results[family][split_name]["summary"]
    return (
        f"{family.upper()} on {split_name} split: mean ROC-AUC {summary['mean_roc_auc']:.3f} "
        f"(std {summary['std_roc_auc']:.3f}), mean PR-AUC {summary['mean_pr_auc']:.3f} "
        f"(std {summary['std_pr_auc']:.3f})."
    )


def build_code_overview(results_json: Path, report_path: Path) -> None:
    results = load_json(results_json)
    best_ablation = max(
        results["ablations"].items(),
        key=lambda item: item[1]["summary"]["mean_roc_auc"],
    )

    with PdfPages(report_path) as pdf:
        add_text_page(
            pdf,
            "Code Overview and Assignment Completion",
            [
                "This document gives a short explanation of the codebase and how the Tox21 assignment was completed.",
                "The project solves a multi-task molecular property prediction problem on the Tox21 dataset with 12 toxicity targets.",
                "Two families of models are implemented: a classical baseline using Morgan fingerprints and Random Forest classifiers, and a graph neural network that operates on molecular graphs built from SMILES strings.",
                "The full pipeline covers dataset loading, feature generation, random and scaffold split evaluation, multi-seed experiments, ablation studies, result aggregation, and PDF report generation.",
            ],
        )
        add_text_page(
            pdf,
            "What Each Module Does",
            [
                "src/config.py defines task names, dataset path, output folders, and default random seeds.",
                "src/data.py downloads or loads tox21.csv.gz, keeps the SMILES column and the 12 task labels, and builds both random and Bemis-Murcko scaffold splits.",
                "src/featurization.py converts molecules into two representations: Morgan fingerprints for classical machine learning, and graph tensors with atom and bond features for the GNN.",
                "src/classical.py trains one Random Forest classifier per task and evaluates the test split with masked metrics.",
                "src/models.py defines a message-passing neural network with bond-type-specific transformations, graph pooling, and a multi-task classification head.",
                "src/train.py handles batching, masked binary cross-entropy loss, positive-class weighting, early stopping on validation ROC-AUC, and final test evaluation.",
                "src/metrics.py computes per-task ROC-AUC and PR-AUC and aggregates scores across tasks.",
                "scripts/run_all.py runs the full experiment suite and stores the raw results in outputs/results.json.",
                "scripts/build_report.py turns the stored results into summary tables, plots, and the main assignment PDF report.",
            ],
        )
        add_text_page(
            pdf,
            "How The Assignment Was Completed",
            [
                "Part 1 was completed with RDKit Morgan fingerprints of size 2048 and radius 2, followed by one Random Forest classifier per toxicity target.",
                "Part 2 was completed by converting each SMILES string into a molecular graph, training a custom message-passing network, and evaluating it on the same 12 prediction tasks.",
                "The report includes both random split and scaffold split comparisons, which is required because scaffold splitting is a stronger test of real-world generalization.",
                "The experiments were run with 3 random seeds (13, 37, 91), so the reported results are mean and standard deviation rather than a single run.",
                "The code also includes ablation experiments over message-passing depth, pooling choice, simplified atom features, and hybrid fusion with fingerprints.",
            ],
        )
        add_text_page(
            pdf,
            "Current Results Snapshot",
            [
                _summary_line(results, "classical", "random"),
                _summary_line(results, "classical", "scaffold"),
                _summary_line(results, "gnn", "random"),
                _summary_line(results, "gnn", "scaffold"),
                (
                    f"Best ablation by mean ROC-AUC: {best_ablation[0]} with ROC-AUC "
                    f"{best_ablation[1]['summary']['mean_roc_auc']:.3f} and PR-AUC "
                    f"{best_ablation[1]['summary']['mean_pr_auc']:.3f}."
                ),
                "Overall interpretation: the GNN improves mean ROC-AUC on the random split, while the classical fingerprint baseline stays competitive and is stronger on PR-AUC in the current setup.",
            ],
        )
        add_text_page(
            pdf,
            "Repository Content For Submission",
            [
                "Files that should be kept in GitHub: src/, scripts/, README.md, requirements.txt, .gitignore, and the final report PDF.",
                "Files that normally should not be uploaded: data/, .deps/, pdf_pages/, local IDE or notebook checkpoints, unrelated local folders, and accidental files not used by the assignment.",
                "outputs/ and figures/ are optional. They can be omitted if the repository already contains clear instructions to regenerate them.",
                "This repository is structured so the experiments can be rerun with python scripts/run_all.py and the report can be rebuilt with python scripts/build_report.py.",
            ],
        )

    print(f"Saved code overview PDF to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", type=Path, default=OUTPUT_DIR / "results.json")
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPORT_DIR / "code_overview_submission.pdf",
    )
    args = parser.parse_args()
    build_code_overview(args.results_json, args.report_path)
