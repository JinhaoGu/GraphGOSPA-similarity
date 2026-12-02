"""Molecules as attributed graphs, and the four property prediction datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

DATA_DIR = Path(__file__).resolve().parent / "data"

# name -> (file in DATA_DIR, SMILES column, target column)
DATASETS = {
    "ESOL": ("ESOL.csv", "smiles", "measured log solubility in mols per litre"),
    "FreeSolv": ("FreeSolv.csv", "smiles", "expt"),
    "Lipophilicity": ("Lipophilicity.csv", "smiles", "exp"),
    "Photoswitch": ("photoswitches.csv", "SMILES", "E isomer pi-pi* wavelength in nm"),
}


def load_dataset(name, path=None):
    """Return (smiles, targets) for one of DATASETS. Rows without a target are dropped."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    file, smiles_col, target_col = DATASETS[name]
    df = pd.read_csv(path or DATA_DIR / file, usecols=[smiles_col, target_col]).dropna()
    return df[smiles_col].str.strip().tolist(), df[target_col].to_numpy(dtype=float)


def mol_to_graph(smiles):
    """Return (atomic numbers, adjacency matrix) of a molecule.

    Hydrogens stay implicit. Aromatic rings are kekulised, so the adjacency
    matrix holds bond orders 1, 2 and 3.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse SMILES {smiles!r}")
    Chem.Kekulize(mol, clearAromaticFlags=True)
    atoms = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])
    adj = Chem.GetAdjacencyMatrix(mol, useBO=True).astype(float)
    return atoms, adj


def molecules_to_graphs(smiles, c, atom_types=None):
    """Convert SMILES strings to graphs (node attributes, adjacency) for graph GOSPA.

    The node attribute of an atom is its one-hot atom type scaled by c/sqrt(2).
    Two different atom types are then at Euclidean distance exactly c, so the
    graph GOSPA node cost is the discrete metric: 0 for the same type and c
    for different types.

    atom_types: atomic numbers that define the one-hot columns. The default is
    every element in `smiles`. Pass the same list when graphs from different
    calls must be compared with each other.
    """
    molecules = [mol_to_graph(s) for s in smiles]
    if atom_types is None:
        atom_types = sorted({int(z) for atoms, _ in molecules for z in atoms})
    column = {z: k for k, z in enumerate(atom_types)}
    scale = c / np.sqrt(2.0)
    graphs = []
    for atoms, adj in molecules:
        attr = np.zeros((len(atoms), len(atom_types)))
        attr[np.arange(len(atoms)), [column[int(z)] for z in atoms]] = scale
        graphs.append((attr, adj))
    return graphs
