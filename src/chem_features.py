"""RDKit molecular descriptor extraction, Morgan fingerprints, Lipinski checks, and 2D SVG rendering."""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D


DESCRIPTOR_NAMES = [
    "MolWt",
    "LogP",
    "HBD",
    "HBA",
    "TPSA",
    "RotatableBonds",
    "AromaticRings",
    "HeavyAtoms",
    "FractionCSP3",
    "QED",
]

FP_BITS = 1024
FP_RADIUS = 2

SAMPLE_DRUGS = {
    "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "Acetaminophen (Paracetamol)": "CC(=O)NC1=CC=C(O)C=C1",
    "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Metformin": "CN(C)C(=N)NC(=N)N",
    "Warfarin": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O",
    "Atorvastatin": "CC(C)C1=C(C(=C(N1CCC(CC(CC(=O)O)O)O)C2=CC=C(C=C2)F)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4",
    "Thalidomide": "O=C1CCC(N2C(=O)C3=CC=CC=C3C2=O)C(=O)N1",
    "Diclofenac": "O=C(O)CC1=CC=CC=C1NC2=C(Cl)C=CC=C2Cl",
    "Amoxicillin": "CC1(C)SC2C(NC(=O)C(N)C3=CC=C(O)C=C3)C(=O)N2C1C(=O)O",
}


def parse_smiles(smiles: str) -> Chem.Mol | None:
    if not smiles or not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles.strip())


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    return {
        "MolWt": round(float(Descriptors.MolWt(mol)), 3),
        "LogP": round(float(Crippen.MolLogP(mol)), 3),
        "HBD": float(Lipinski.NumHDonors(mol)),
        "HBA": float(Lipinski.NumHAcceptors(mol)),
        "TPSA": round(float(rdMolDescriptors.CalcTPSA(mol)), 3),
        "RotatableBonds": float(Lipinski.NumRotatableBonds(mol)),
        "AromaticRings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "HeavyAtoms": float(mol.GetNumHeavyAtoms()),
        "FractionCSP3": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 3),
        "QED": round(float(QED.qed(mol)), 3),
    }


def compute_morgan_fp(mol: Chem.Mol, radius: int = FP_RADIUS, n_bits: int = FP_BITS) -> np.ndarray:
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def smiles_to_feature_vector(smiles: str) -> tuple[np.ndarray, dict[str, float]]:
    mol = parse_smiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    desc = compute_descriptors(mol)
    desc_vec = np.array([desc[k] for k in DESCRIPTOR_NAMES], dtype=np.float32)
    fp_vec = compute_morgan_fp(mol)
    return np.concatenate([desc_vec, fp_vec]), desc


def check_lipinski_rule_of_five(desc: dict[str, float]) -> dict[str, Any]:
    rules = {
        "Molecular Weight <= 500 Da": desc["MolWt"] <= 500.0,
        "LogP <= 5.0": desc["LogP"] <= 5.0,
        "H-Bond Donors <= 5": desc["HBD"] <= 5.0,
        "H-Bond Acceptors <= 10": desc["HBA"] <= 10.0,
    }
    violations = sum(1 for passed in rules.values() if not passed)
    return {
        "rules": rules,
        "violations": violations,
        "passes_lipinski": violations <= 1,
        "verdict": "Drug-like (Passes Ro5)" if violations <= 1 else f"Caution ({violations} Ro5 Violations)",
    }


def render_molecule_svg(smiles: str, width: int = 420, height: int = 280) -> str:
    mol = parse_smiles(smiles)
    if mol is None:
        return ""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
