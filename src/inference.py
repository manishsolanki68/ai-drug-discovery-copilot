"""Inference and SHAP explainability for ESOL solubility and Tox21 clinical toxicity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.chem_features import (
    DESCRIPTOR_NAMES,
    FP_BITS,
    check_lipinski_rule_of_five,
    smiles_to_feature_vector,
)


FEATURE_NAMES = DESCRIPTOR_NAMES + [f"MorganFP_{i}" for i in range(FP_BITS)]


def classify_solubility(log_s: float) -> str:
    if log_s >= -2.0:
        return "Highly Soluble"
    if log_s >= -4.0:
        return "Moderately Soluble"
    if log_s >= -6.0:
        return "Poorly Soluble"
    return "Insoluble"


def classify_toxicity_band(prob: float) -> str:
    if prob >= 0.55:
        return "High Toxicity Risk"
    if prob >= 0.30:
        return "Moderate Toxicity Risk"
    return "Low Toxicity Risk"


def predict_compound(
    smiles: str,
    esol_model: Any,
    tox21_model: Any,
    compute_local_shap: bool = True,
) -> dict[str, Any]:
    feat_vec, descriptors = smiles_to_feature_vector(smiles)
    X = feat_vec.reshape(1, -1)

    log_s = float(esol_model.predict(X)[0])
    tox_prob = float(tox21_model.predict_proba(X)[0, 1])
    lipinski = check_lipinski_rule_of_five(descriptors)

    shap_df = pd.DataFrame(columns=["Feature", "SHAP_Impact"])
    if compute_local_shap:
        try:
            explainer = shap.TreeExplainer(tox21_model)
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[1]
            vals = np.asarray(sv).reshape(-1)
            desc_vals = vals[: len(DESCRIPTOR_NAMES)]
            fp_sum = float(vals[len(DESCRIPTOR_NAMES) :].sum())
            rows = [
                {"Feature": name, "SHAP_Impact": round(float(val), 4)}
                for name, val in zip(DESCRIPTOR_NAMES, desc_vals)
            ]
            rows.append({"Feature": "Substructure Fingerprints (Net)", "SHAP_Impact": round(fp_sum, 4)})
            shap_df = pd.DataFrame(rows).sort_values("SHAP_Impact", key=lambda s: s.abs(), ascending=False)
        except Exception:
            pass

    return {
        "smiles": smiles.strip(),
        "descriptors": descriptors,
        "lipinski": lipinski,
        "predicted_log_s": round(log_s, 3),
        "solubility_class": classify_solubility(log_s),
        "toxicity_probability": round(tox_prob, 4),
        "toxicity_band": classify_toxicity_band(tox_prob),
        "local_shap": shap_df,
    }


def batch_screen_smiles(
    smiles_list: list[str],
    esol_model: Any,
    tox21_model: Any,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for raw in smiles_list:
        smi = raw.strip()
        if not smi:
            continue
        try:
            res = predict_compound(smi, esol_model, tox21_model, compute_local_shap=False)
            rows.append(
                {
                    "SMILES": smi,
                    "MolWt": res["descriptors"]["MolWt"],
                    "LogP": res["descriptors"]["LogP"],
                    "QED": res["descriptors"]["QED"],
                    "Lipinski_Violations": res["lipinski"]["violations"],
                    "Predicted_LogS": res["predicted_log_s"],
                    "Solubility_Class": res["solubility_class"],
                    "Toxicity_Risk_Pct": round(res["toxicity_probability"] * 100, 1),
                    "Toxicity_Band": res["toxicity_band"],
                }
            )
        except Exception as exc:
            rows.append({"SMILES": smi, "Toxicity_Band": f"Invalid SMILES: {exc}"})
    return pd.DataFrame(rows)
