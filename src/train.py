from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import TASK_NAMES
from .metrics import compute_multitask_metrics
from .models import MolecularMPNN
from .utils import set_seed


@dataclass
class GraphExample:
    node_features: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray
    labels: np.ndarray
    mask: np.ndarray
    fingerprints: np.ndarray | None = None


class GraphDataset(Dataset):
    def __init__(self, examples: list[GraphExample]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> GraphExample:
        return self.examples[idx]


def collate_graph_examples(batch: list[GraphExample]) -> dict[str, torch.Tensor]:
    node_features = []
    edge_indices = []
    edge_types = []
    batch_index = []
    labels = []
    masks = []
    fingerprints = []
    node_offset = 0

    for graph_id, example in enumerate(batch):
        n_nodes = example.node_features.shape[0]
        node_features.append(torch.tensor(example.node_features, dtype=torch.float32))
        labels.append(torch.tensor(example.labels, dtype=torch.float32))
        masks.append(torch.tensor(example.mask, dtype=torch.float32))
        batch_index.append(torch.full((n_nodes,), graph_id, dtype=torch.long))

        if example.edge_index.size:
            edge_indices.append(torch.tensor(example.edge_index + node_offset, dtype=torch.long))
            edge_types.append(torch.tensor(example.edge_type, dtype=torch.long))
        node_offset += n_nodes

        if example.fingerprints is not None:
            fingerprints.append(torch.tensor(example.fingerprints, dtype=torch.float32))

    edge_index = torch.cat(edge_indices, dim=1) if edge_indices else torch.zeros((2, 0), dtype=torch.long)
    edge_type = torch.cat(edge_types, dim=0) if edge_types else torch.zeros((0,), dtype=torch.long)
    fingerprint_tensor = torch.stack(fingerprints) if fingerprints else None

    return {
        "node_features": torch.cat(node_features, dim=0),
        "edge_index": edge_index,
        "edge_type": edge_type,
        "batch_index": torch.cat(batch_index, dim=0),
        "labels": torch.stack(labels),
        "masks": torch.stack(masks),
        "fingerprints": fingerprint_tensor,
    }


def _masked_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    masks: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    losses = loss_fn(logits, labels)
    losses = losses * masks
    return losses.sum() / masks.sum().clamp_min(1.0)


def _compute_pos_weight(examples: list[GraphExample]) -> torch.Tensor:
    labels = np.stack([item.labels for item in examples], axis=0)
    masks = np.stack([item.mask for item in examples], axis=0)
    positives = (labels * masks).sum(axis=0)
    negatives = ((1.0 - labels) * masks).sum(axis=0)
    pos_weight = negatives / np.clip(positives, 1.0, None)
    pos_weight = np.clip(pos_weight, 1.0, 25.0)
    return torch.tensor(pos_weight, dtype=torch.float32)


def _evaluate_model(model: MolecularMPNN, dataloader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_labels = []
    all_scores = []
    all_masks = []
    with torch.no_grad():
        for batch in dataloader:
            batch = {key: value.to(device) if value is not None else None for key, value in batch.items()}
            logits, _ = model(
                batch["node_features"],
                batch["edge_index"],
                batch["edge_type"],
                batch["batch_index"],
                batch["fingerprints"],
            )
            scores = torch.sigmoid(logits)
            all_labels.append(batch["labels"].cpu().numpy())
            all_scores.append(scores.cpu().numpy())
            all_masks.append(batch["masks"].cpu().numpy())

    labels = np.concatenate(all_labels, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    return compute_multitask_metrics(labels, scores, masks, TASK_NAMES)


def train_gnn(
    all_examples: list[GraphExample],
    split_indices: dict[str, np.ndarray],
    seed: int,
    hidden_dim: int = 128,
    num_layers: int = 3,
    dropout: float = 0.1,
    readout: str = "mean",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    batch_size: int = 64,
    max_epochs: int = 40,
    patience: int = 8,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_examples = [all_examples[idx] for idx in split_indices["train"]]
    val_examples = [all_examples[idx] for idx in split_indices["val"]]
    test_examples = [all_examples[idx] for idx in split_indices["test"]]

    input_dim = train_examples[0].node_features.shape[1]
    fingerprint_dim = 0 if train_examples[0].fingerprints is None else train_examples[0].fingerprints.shape[0]

    model = MolecularMPNN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=len(TASK_NAMES),
        num_layers=num_layers,
        dropout=dropout,
        readout=readout,
        fingerprint_dim=fingerprint_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    pos_weight = _compute_pos_weight(train_examples).to(device)

    train_loader = DataLoader(GraphDataset(train_examples), batch_size=batch_size, shuffle=True, collate_fn=collate_graph_examples)
    val_loader = DataLoader(GraphDataset(val_examples), batch_size=batch_size, shuffle=False, collate_fn=collate_graph_examples)
    test_loader = DataLoader(GraphDataset(test_examples), batch_size=batch_size, shuffle=False, collate_fn=collate_graph_examples)

    best_state = None
    best_val_score = -np.inf
    epochs_without_improvement = 0

    for _epoch in range(max_epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) if value is not None else None for key, value in batch.items()}
            optimizer.zero_grad()
            logits, _ = model(
                batch["node_features"],
                batch["edge_index"],
                batch["edge_type"],
                batch["batch_index"],
                batch["fingerprints"],
            )
            loss = _masked_bce_loss(logits, batch["labels"], batch["masks"], pos_weight=pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        val_metrics = _evaluate_model(model, val_loader, device)
        val_score = val_metrics["aggregate"]["mean_roc_auc"]
        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return _evaluate_model(model, test_loader, device)
