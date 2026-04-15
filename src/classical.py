from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import TASK_NAMES
from .metrics import compute_multitask_metrics


def run_classical_baseline(
    fingerprints: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    split_indices: dict[str, np.ndarray],
    seed: int,
) -> dict:
    train_idx = split_indices["train"]
    test_idx = split_indices["test"]

    predictions = np.full((len(test_idx), len(TASK_NAMES)), 0.5, dtype=np.float32)
    for task_idx, _task_name in enumerate(TASK_NAMES):
        train_mask = masks[train_idx, task_idx].astype(bool)
        test_mask = masks[test_idx, task_idx].astype(bool)
        if train_mask.sum() < 10 or test_mask.sum() == 0:
            continue

        x_train = fingerprints[train_idx][train_mask]
        y_train = labels[train_idx, task_idx][train_mask]
        model = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
        model.fit(x_train, y_train)
        predictions[:, task_idx] = model.predict_proba(fingerprints[test_idx])[:, 1]

    metrics = compute_multitask_metrics(
        y_true=labels[test_idx],
        y_score=predictions,
        mask=masks[test_idx],
        task_names=TASK_NAMES,
    )
    return metrics
