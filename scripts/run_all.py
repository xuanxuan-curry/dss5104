from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEPS = ROOT / ".deps"
if DEPS.exists():
    sys.path.append(str(DEPS))

from src.classical import run_classical_baseline
from src.config import DATA_DIR, DEFAULT_SEEDS, OUTPUT_DIR, TASK_NAMES
from src.data import load_tox21, split_indices_random, split_indices_scaffold
from src.featurization import morgan_fingerprints, smiles_to_graph
from src.metrics import summarize_runs
from src.train import GraphExample, train_gnn
from src.utils import ensure_dir, save_json


def silence_rdkit_logging() -> None:
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def build_examples(
    smiles_list: list[str],
    labels: np.ndarray,
    masks: np.ndarray,
    fingerprints: np.ndarray | None = None,
    rich_features: bool = True,
    include_fingerprints: bool = False,
) -> list[GraphExample]:
    examples = []
    for idx, smiles in enumerate(smiles_list):
        graph = smiles_to_graph(smiles, rich_features=rich_features)
        if graph is None:
            continue
        fp = fingerprints[idx] if include_fingerprints and fingerprints is not None else None
        examples.append(
            GraphExample(
                node_features=graph["node_features"],
                edge_index=graph["edge_index"],
                edge_type=graph["edge_type"],
                labels=labels[idx],
                mask=masks[idx],
                fingerprints=fp,
            )
        )
    return examples


def normalize_dataset(df):
    valid_graph_indices = []
    for idx, smiles in enumerate(df["smiles"].tolist()):
        graph = smiles_to_graph(smiles, rich_features=True)
        if graph is not None:
            valid_graph_indices.append(idx)
    return df.iloc[valid_graph_indices].reset_index(drop=True)


def run_suite(output_dir: Path, seeds: list[int]) -> None:
    ensure_dir(output_dir)
    silence_rdkit_logging()
    df = normalize_dataset(load_tox21(DATA_DIR))
    smiles = df["smiles"].tolist()
    labels = df[TASK_NAMES].to_numpy(dtype=np.float32)
    masks = ~np.isnan(labels)
    labels = np.nan_to_num(labels, nan=0.0).astype(np.float32)

    fingerprints = morgan_fingerprints(smiles, radius=2, n_bits=2048)

    splitters = {
        "random": lambda seed: split_indices_random(len(df), seed=seed),
        "scaffold": lambda seed: split_indices_scaffold(smiles, seed=seed),
    }

    results = {"classical": {}, "gnn": {}, "ablations": {}}

    for split_name, splitter in splitters.items():
        classical_runs = []
        gnn_runs = []
        for seed in seeds:
            split_indices = splitter(seed)
            classical_runs.append(
                {
                    "seed": seed,
                    "metrics": run_classical_baseline(
                        fingerprints=fingerprints,
                        labels=labels,
                        masks=masks,
                        split_indices=split_indices,
                        seed=seed,
                    ),
                }
            )
            gnn_examples = build_examples(smiles, labels, masks, rich_features=True)
            gnn_runs.append(
                {
                    "seed": seed,
                    "metrics": train_gnn(
                        all_examples=gnn_examples,
                        split_indices=split_indices,
                        seed=seed,
                        hidden_dim=128,
                        num_layers=3,
                        readout="mean",
                        batch_size=64,
                        max_epochs=35,
                        patience=6,
                    ),
                }
            )

        results["classical"][split_name] = {
            "runs": classical_runs,
            "summary": summarize_runs([item["metrics"] for item in classical_runs]),
        }
        results["gnn"][split_name] = {
            "runs": gnn_runs,
            "summary": summarize_runs([item["metrics"] for item in gnn_runs]),
        }

    ablation_configs = {
        "layers_2_mean": {"num_layers": 2, "readout": "mean", "rich_features": True, "include_fingerprints": False},
        "layers_4_mean": {"num_layers": 4, "readout": "mean", "rich_features": True, "include_fingerprints": False},
        "layers_3_sum": {"num_layers": 3, "readout": "sum", "rich_features": True, "include_fingerprints": False},
        "layers_3_mean_basic_atoms": {
            "num_layers": 3,
            "readout": "mean",
            "rich_features": False,
            "include_fingerprints": False,
        },
        "layers_3_mean_hybrid_fp": {
            "num_layers": 3,
            "readout": "mean",
            "rich_features": True,
            "include_fingerprints": True,
        },
    }

    for config_name, config in ablation_configs.items():
        runs = []
        for seed in seeds:
            split_indices = splitters["random"](seed)
            examples = build_examples(
                smiles,
                labels,
                masks,
                fingerprints=fingerprints,
                rich_features=config["rich_features"],
                include_fingerprints=config["include_fingerprints"],
            )
            runs.append(
                {
                    "seed": seed,
                    "metrics": train_gnn(
                        all_examples=examples,
                        split_indices=split_indices,
                        seed=seed,
                        hidden_dim=128,
                        num_layers=config["num_layers"],
                        readout=config["readout"],
                        batch_size=64,
                        max_epochs=30,
                        patience=5,
                    ),
                }
            )

        results["ablations"][config_name] = {
            "config": config,
            "runs": runs,
            "summary": summarize_runs([item["metrics"] for item in runs]),
        }

    save_json(output_dir / "results.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = parser.parse_args()
    run_suite(args.output_dir, args.seeds)


if __name__ == "__main__":
    main()
