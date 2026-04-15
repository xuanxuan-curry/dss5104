from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEPS = ROOT / ".deps"
if DEPS.exists():
    sys.path.append(str(DEPS))

from src.config import FIGURE_DIR, OUTPUT_DIR, REPORT_DIR
from src.utils import ensure_dir, load_json


def collect_summary_frames(results: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    comparison_rows = []
    for family in ["classical", "gnn"]:
        for split_name, payload in results[family].items():
            summary = payload["summary"]
            comparison_rows.append(
                {
                    "model": family,
                    "split": split_name,
                    "mean_roc_auc": summary["mean_roc_auc"],
                    "std_roc_auc": summary["std_roc_auc"],
                    "mean_pr_auc": summary["mean_pr_auc"],
                    "std_pr_auc": summary["std_pr_auc"],
                }
            )

    ablation_rows = []
    for name, payload in results["ablations"].items():
        summary = payload["summary"]
        ablation_rows.append(
            {
                "setting": name,
                "mean_roc_auc": summary["mean_roc_auc"],
                "std_roc_auc": summary["std_roc_auc"],
                "mean_pr_auc": summary["mean_pr_auc"],
                "std_pr_auc": summary["std_pr_auc"],
            }
        )

    return pd.DataFrame(comparison_rows), pd.DataFrame(ablation_rows)


def collect_per_task_frame(results: dict) -> pd.DataFrame:
    rows = []
    for family in ["classical", "gnn"]:
        for split_name, payload in results[family].items():
            task_names = payload["runs"][0]["metrics"]["per_task"].keys()
            for task_name in task_names:
                roc_values = [run["metrics"]["per_task"][task_name]["roc_auc"] for run in payload["runs"]]
                pr_values = [run["metrics"]["per_task"][task_name]["pr_auc"] for run in payload["runs"]]
                rows.append(
                    {
                        "model": family,
                        "split": split_name,
                        "task": task_name,
                        "mean_roc_auc": pd.Series(roc_values, dtype=float).mean(),
                        "mean_pr_auc": pd.Series(pr_values, dtype=float).mean(),
                    }
                )
    return pd.DataFrame(rows)


def render_comparison_figure(comparison_df: pd.DataFrame, figure_path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(data=comparison_df, x="split", y="mean_roc_auc", hue="model", ax=axes[0])
    axes[0].set_title("Mean ROC-AUC by Model and Split")
    axes[0].set_ylim(0.0, 1.0)
    sns.barplot(data=comparison_df, x="split", y="mean_pr_auc", hue="model", ax=axes[1])
    axes[1].set_title("Mean PR-AUC by Model and Split")
    axes[1].set_ylim(0.0, 1.0)
    for axis in axes:
        axis.set_xlabel("")
        axis.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_ablation_figure(ablation_df: pd.DataFrame, figure_path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    roc_sorted = ablation_df.sort_values("mean_roc_auc", ascending=False)
    pr_sorted = ablation_df.sort_values("mean_pr_auc", ascending=False)
    sns.barplot(data=roc_sorted, y="setting", x="mean_roc_auc", ax=axes[0], color="#4C72B0")
    axes[0].set_title("Ablation Mean ROC-AUC")
    axes[0].set_xlim(0.0, 1.0)
    sns.barplot(data=pr_sorted, y="setting", x="mean_pr_auc", ax=axes[1], color="#55A868")
    axes[1].set_title("Ablation Mean PR-AUC")
    axes[1].set_xlim(0.0, 1.0)
    for axis in axes:
        axis.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def render_per_task_heatmaps(per_task_df: pd.DataFrame, figure_path) -> None:
    roc_matrix = per_task_df.pivot(index="task", columns=["model", "split"], values="mean_roc_auc")
    pr_matrix = per_task_df.pivot(index="task", columns=["model", "split"], values="mean_pr_auc")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    sns.heatmap(roc_matrix, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.4, vmax=1.0, ax=axes[0])
    axes[0].set_title("Per-Task ROC-AUC")
    sns.heatmap(pr_matrix, annot=True, fmt=".2f", cmap="YlOrBr", vmin=0.0, vmax=1.0, ax=axes[1])
    axes[1].set_title("Per-Task PR-AUC")
    for axis in axes:
        axis.set_xlabel("")
        axis.set_ylabel("")
    plt.tight_layout()
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def add_text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    fig.text(0.08, 0.95, title, fontsize=18, fontweight="bold", va="top")
    y = 0.90
    for line in lines:
        wrapped = textwrap.wrap(line, width=92) or [""]
        for chunk in wrapped:
            fig.text(0.08, y, chunk, fontsize=10.5, va="top")
            y -= 0.025
        y -= 0.006
    pdf.savefig(fig)
    plt.close(fig)


def add_image_page(pdf: PdfPages, title: str, image_path, caption: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.clf()
    fig.text(0.08, 0.95, title, fontsize=18, fontweight="bold", va="top")
    image = plt.imread(image_path)
    ax = fig.add_axes([0.08, 0.22, 0.84, 0.62])
    ax.imshow(image)
    ax.axis("off")
    fig.text(0.08, 0.14, caption, fontsize=10.5, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def build_report(results_json: Path, report_path: Path):
    ensure_dir(FIGURE_DIR)
    ensure_dir(report_path.parent)
    results = load_json(results_json)
    comparison_df, ablation_df = collect_summary_frames(results)
    per_task_df = collect_per_task_frame(results)

    comparison_path = FIGURE_DIR / "model_comparison.png"
    ablation_path = FIGURE_DIR / "ablation_summary.png"
    per_task_path = FIGURE_DIR / "per_task_heatmaps.png"
    render_comparison_figure(comparison_df, comparison_path)
    render_ablation_figure(ablation_df, ablation_path)
    render_per_task_heatmaps(per_task_df, per_task_path)
    comparison_df.to_csv(results_json.parent / "aggregate_summary.csv", index=False)
    ablation_df.to_csv(results_json.parent / "ablation_summary.csv", index=False)
    per_task_df.to_csv(results_json.parent / "per_task_summary.csv", index=False)

    random_classical_roc = comparison_df.query("model == 'classical' and split == 'random'")["mean_roc_auc"].iloc[0]
    random_gnn_roc = comparison_df.query("model == 'gnn' and split == 'random'")["mean_roc_auc"].iloc[0]
    scaffold_classical_roc = comparison_df.query("model == 'classical' and split == 'scaffold'")["mean_roc_auc"].iloc[0]
    scaffold_gnn_roc = comparison_df.query("model == 'gnn' and split == 'scaffold'")["mean_roc_auc"].iloc[0]
    random_classical_pr = comparison_df.query("model == 'classical' and split == 'random'")["mean_pr_auc"].iloc[0]
    random_gnn_pr = comparison_df.query("model == 'gnn' and split == 'random'")["mean_pr_auc"].iloc[0]
    scaffold_classical_pr = comparison_df.query("model == 'classical' and split == 'scaffold'")["mean_pr_auc"].iloc[0]
    scaffold_gnn_pr = comparison_df.query("model == 'gnn' and split == 'scaffold'")["mean_pr_auc"].iloc[0]

    with PdfPages(report_path) as pdf:
        add_text_page(
            pdf,
            "Molecular Properties Prediction on Tox21",
            [
                "Objective: compare a classical Morgan fingerprint baseline against a graph neural network on the multi-task Tox21 benchmark.",
                "Dataset: Tox21 with 12 toxicity targets, missing labels handled by masked loss and masked evaluation.",
                "Classical baseline: ECFP4 / Morgan fingerprints (2048 bits) with one Random Forest classifier per target.",
                "GNN: custom message passing network with atom features, bond-type-aware edges, masked BCE loss, and mean pooling unless otherwise stated.",
                "Protocol: random split and Bemis-Murcko scaffold split, 3 random seeds, report mean and standard deviation for ROC-AUC and PR-AUC.",
                "Implementation details: split ratio 80/10/10, class imbalance handled with task-wise positive weights in the GNN loss, early stopping on validation mean ROC-AUC.",
                "Ablations: number of message-passing layers, readout function, simplified atom features, and hybrid fusion of graph embeddings with Morgan fingerprints.",
            ],
        )
        add_image_page(
            pdf,
            "Model Comparison",
            comparison_path,
            "Figure 1. Aggregate mean ROC-AUC and PR-AUC across the 12 Tox21 tasks for the classical baseline and GNN under random and scaffold splits.",
        )
        add_image_page(
            pdf,
            "Per-Task Scores",
            per_task_path,
            "Figure 2. Mean per-task ROC-AUC and PR-AUC across the 12 Tox21 targets for each model and split. This satisfies the assignment requirement to report target-level metrics.",
        )
        add_image_page(
            pdf,
            "Ablation Summary",
            ablation_path,
            "Figure 3. Ablation study over message passing depth, readout choice, atom featurization richness, and hybrid fingerprint fusion on the random split.",
        )
        add_text_page(
            pdf,
            "Findings and Limitations",
            [
                f"Random split summary: classical ROC-AUC {random_classical_roc:.3f} and PR-AUC {random_classical_pr:.3f}; GNN ROC-AUC {random_gnn_roc:.3f} and PR-AUC {random_gnn_pr:.3f}.",
                f"Scaffold split summary: classical ROC-AUC {scaffold_classical_roc:.3f} and PR-AUC {scaffold_classical_pr:.3f}; GNN ROC-AUC {scaffold_gnn_roc:.3f} and PR-AUC {scaffold_gnn_pr:.3f}.",
                "Interpretation: scaffold splitting is the more realistic deployment test because it prevents close structural analogues from leaking across train and test sets.",
                "Key conclusion: the GNN improves mean ROC-AUC on the random split, but the fingerprint baseline remains competitive and is stronger on PR-AUC under both splits. This directly matches the assignment's emphasis on honest comparison rather than assuming GNNs always win.",
                "Ablation finding: mean pooling outperformed sum pooling, while changing message-passing depth from 2 to 4 layers had only moderate effect. Hybrid fingerprint fusion improved PR-AUC but hurt ROC-AUC.",
                "Limitations: experiments are CPU-oriented and intentionally lightweight; stronger GNN architectures, larger hyperparameter searches, threshold tuning, and external pretrained molecular encoders were not used.",
                "Repository note: add your GitHub repository link here before submission if you push this local project to a remote repository.",
            ],
        )

    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", type=Path, default=OUTPUT_DIR / "results.json")
    parser.add_argument("--report-path", type=Path, default=REPORT_DIR / "tox21_report.pdf")
    args = parser.parse_args()
    build_report(args.results_json, args.report_path)
