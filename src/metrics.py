from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe_binary_metric(metric_fn, y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(metric_fn(y_true, y_score))


def compute_multitask_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    mask: np.ndarray,
    task_names: Iterable[str],
) -> dict:
    task_names = list(task_names)
    per_task: dict[str, dict[str, float]] = {}
    roc_values: list[float] = []
    pr_values: list[float] = []

    for idx, task_name in enumerate(task_names):
        valid = mask[:, idx].astype(bool)
        task_true = y_true[valid, idx]
        task_score = y_score[valid, idx]
        roc_auc = _safe_binary_metric(roc_auc_score, task_true, task_score)
        pr_auc = _safe_binary_metric(average_precision_score, task_true, task_score)
        per_task[task_name] = {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "n_valid": int(valid.sum()),
            "positive_rate": float(np.nanmean(task_true)) if len(task_true) else float("nan"),
        }
        if not np.isnan(roc_auc):
            roc_values.append(roc_auc)
        if not np.isnan(pr_auc):
            pr_values.append(pr_auc)

    return {
        "per_task": per_task,
        "aggregate": {
            "mean_roc_auc": float(np.nanmean(roc_values)),
            "median_roc_auc": float(np.nanmedian(roc_values)),
            "mean_pr_auc": float(np.nanmean(pr_values)),
            "median_pr_auc": float(np.nanmedian(pr_values)),
        },
    }


def summarize_runs(run_metrics: list[dict]) -> dict:
    roc_scores = [item["aggregate"]["mean_roc_auc"] for item in run_metrics]
    pr_scores = [item["aggregate"]["mean_pr_auc"] for item in run_metrics]
    return {
        "n_runs": len(run_metrics),
        "mean_roc_auc": float(np.nanmean(roc_scores)),
        "std_roc_auc": float(np.nanstd(roc_scores, ddof=0)),
        "mean_pr_auc": float(np.nanmean(pr_scores)),
        "std_pr_auc": float(np.nanstd(pr_scores, ddof=0)),
    }
