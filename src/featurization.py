from __future__ import annotations

import numpy as np


ATOM_SYMBOLS = ["B", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "Other"]
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
NUM_HS = [0, 1, 2, 3, 4]
HYBRIDIZATIONS = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"]
BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]


def _one_hot(value, categories):
    encoded = [0.0] * len(categories)
    try:
        encoded[categories.index(value)] = 1.0
    except ValueError:
        encoded[-1] = 1.0
    return encoded


def morgan_fingerprints(smiles_list: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fingerprints = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for idx, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        fp = generator.GetFingerprint(mol)
        DataStructs.ConvertToNumpyArray(fp, fingerprints[idx])
    return fingerprints


def _atom_features(atom, rich_features: bool = True) -> list[float]:
    symbol = atom.GetSymbol() if atom.GetSymbol() in ATOM_SYMBOLS[:-1] else "Other"
    features = []
    features.extend(_one_hot(symbol, ATOM_SYMBOLS))
    features.extend(_one_hot(atom.GetDegree(), DEGREES))
    features.extend(_one_hot(atom.GetFormalCharge(), FORMAL_CHARGES))
    if rich_features:
        hybridization = str(atom.GetHybridization())
        hybridization = hybridization if hybridization in HYBRIDIZATIONS[:-1] else "OTHER"
        features.extend(_one_hot(hybridization, HYBRIDIZATIONS))
        features.extend(_one_hot(atom.GetTotalNumHs(includeNeighbors=True), NUM_HS))
        features.extend(
            [
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
                float(atom.GetMass() / 200.0),
                float(atom.GetAtomicNum() / 100.0),
            ]
        )
    else:
        features.extend([float(atom.GetIsAromatic()), float(atom.IsInRing())])
    return features


def _bond_type_to_id(bond) -> int:
    bond_type = str(bond.GetBondType())
    if bond_type not in BOND_TYPES:
        return 0
    return BOND_TYPES.index(bond_type)


def smiles_to_graph(smiles: str, rich_features: bool = True) -> dict | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    node_features = np.array([_atom_features(atom, rich_features=rich_features) for atom in mol.GetAtoms()], dtype=np.float32)

    edge_index = []
    edge_type = []
    for bond in mol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        bond_id = _bond_type_to_id(bond)
        edge_index.append((start, end))
        edge_index.append((end, start))
        edge_type.append(bond_id)
        edge_type.append(bond_id)

    if edge_index:
        edge_index_array = np.array(edge_index, dtype=np.int64).T
        edge_type_array = np.array(edge_type, dtype=np.int64)
    else:
        edge_index_array = np.zeros((2, 0), dtype=np.int64)
        edge_type_array = np.zeros((0,), dtype=np.int64)

    return {
        "node_features": node_features,
        "edge_index": edge_index_array,
        "edge_type": edge_type_array,
    }
