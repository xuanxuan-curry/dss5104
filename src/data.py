from __future__ import annotations

import gzip
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_FILENAME, DATA_URL, DEFAULT_SPLIT_FRACTIONS, TASK_NAMES
from .utils import ensure_dir


def download_tox21(data_dir: Path) -> Path:
    data_dir = ensure_dir(data_dir)
    dataset_path = data_dir / DATA_FILENAME
    if dataset_path.exists():
        return dataset_path
    urllib.request.urlretrieve(DATA_URL, dataset_path)
    return dataset_path


def load_tox21(data_dir: Path) -> pd.DataFrame:
    dataset_path = download_tox21(data_dir)
    if dataset_path.suffix == ".gz":
        with gzip.open(dataset_path, "rt", encoding="utf-8") as handle:
            df = pd.read_csv(handle)
    else:
        df = pd.read_csv(dataset_path)

    smiles_column = "smiles" if "smiles" in df.columns else "mol"
    if smiles_column != "smiles":
        df = df.rename(columns={smiles_column: "smiles"})

    keep_columns = ["smiles"] + [col for col in TASK_NAMES if col in df.columns]
    df = df[keep_columns].copy()
    if "smiles" not in df.columns:
        raise ValueError("Dataset does not contain a SMILES column.")
    return df


def split_indices_random(
    n_samples: int,
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
) -> dict[str, np.ndarray]:
    train_frac, val_frac, test_frac = fractions
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("Split fractions must sum to 1.")
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    n_train = int(train_frac * n_samples)
    n_val = int(val_frac * n_samples)
    return {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }


def _murcko_scaffold(smiles: str) -> str:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f"INVALID::{smiles}"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold or f"NOSCAFFOLD::{smiles}"


def split_indices_scaffold(
    smiles_list: list[str],
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
) -> dict[str, np.ndarray]:
    train_frac, val_frac, test_frac = fractions
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("Split fractions must sum to 1.")

    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, smiles in enumerate(smiles_list):
        grouped[_murcko_scaffold(smiles)].append(idx)

    rng = np.random.default_rng(seed)
    scaffold_groups = list(grouped.values())
    scaffold_groups.sort(key=lambda group: (-len(group), rng.random()))

    n_samples = len(smiles_list)
    train_target = int(train_frac * n_samples)
    val_target = int(val_frac * n_samples)

    splits = {"train": [], "val": [], "test": []}
    for group in scaffold_groups:
        if len(splits["train"]) + len(group) <= train_target:
            splits["train"].extend(group)
        elif len(splits["val"]) + len(group) <= val_target:
            splits["val"].extend(group)
        else:
            splits["test"].extend(group)

    return {key: np.array(value, dtype=int) for key, value in splits.items()}
