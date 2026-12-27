# AI Drug Discovery & Clinical Safety Co-Pilot

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-0F766E)](https://www.rdkit.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ESOL_%26_Tox21-189AB4)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Model_Weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)

An end-to-end **Cheminformatics ML & Clinical Safety RAG** application that predicts aqueous solubility (**MoleculeNet ESOL**) and clinical toxicity (**MoleculeNet Tox21**) directly from SMILES strings, renders interactive 2D molecular structures with **Lipinski's Rule of Five** and **SHAP** explanations, and answers clinical safety questions with inline citations grounded in **openFDA Drug Labels**.

> **Live Demo:** [Open Live Streamlit App](https://ai-drug-discovery-copilot.streamlit.app/)
> **Model Weights & FDA Safety Index:** [Hugging Face Hub — drug-discovery-safety-models](https://huggingface.co/manishsolanki68/drug-discovery-safety-models)

## Architecture

```mermaid
flowchart LR
    S["SMILES Input"] --> R["RDKit Descriptors + Morgan FP (1024-bit) + 2D SVG"]
    R --> E["XGBoost ESOL Solubility Regressor (LogS)"]
    R --> T["XGBoost Tox21 Clinical Toxicity Classifier"]
    T --> SH["SHAP TreeExplainer (Local Risk Drivers)"]
    Q["Clinical Safety Question"] --> RET["TF-IDF Hybrid Retriever over OpenFDA Labels"]
    RET --> LLM["Gemini 3.5 / Groq Grounded Citation Synthesis"]
    E --> UI["Streamlit 3-Tab Co-Pilot UI"]
    SH --> UI
    LLM --> UI
```
## Model Performance (5-Fold CV)

- **Tox21 Clinical Toxicity Classifier (XGBoost):** `0.7955` ROC-AUC
- **ESOL Aqueous Solubility Regressor (XGBoost):** `0.633` RMSE (LogS)
- **OpenFDA Clinical Safety RAG Corpus:** `554` verified drug-label safety chunks

## App Preview

<img width="1358" height="466" alt="image" src="https://github.com/user-attachments/assets/69e6ce31-341a-4fbb-935f-731014f28512" />
<img width="1357" height="571" alt="image" src="https://github.com/user-attachments/assets/445722b7-d9b1-4b11-b4b3-53ad5d7986e2" />
<img width="1359" height="570" alt="image" src="https://github.com/user-attachments/assets/4ebb7969-b6d2-4f13-a41f-fcb54d754421" />
<img width="1355" height="567" alt="image" src="https://github.com/user-attachments/assets/c1512483-958a-4262-92b6-f4004d2a7af8" />


## Key Engineering Highlights

- **Cheminformatics Pipeline (`src/chem_features.py` & `src/inference.py`)**: Extracts 10 physicochemical descriptors (`MolWt`, `LogP`, `HBD`, `HBA`, `TPSA`, `RotatableBonds`, `AromaticRings`, `HeavyAtoms`, `FractionCSP3`, `QED`) plus 1024-bit Morgan fingerprints (ECFP4), evaluates Lipinski's Rule of Five, and renders dependency-free 2D SVG structures via `MolDraw2DSVG`.
- **Dual-Task Modeling (`notebooks/drug_discovery_training_pipeline.ipynb`)**: Benchmarks XGBoost, LightGBM, and CatBoost via 5-fold CV on MoleculeNet **ESOL** (regression RMSE / $R^2$) and **Tox21** (binary composite toxicity ROC-AUC / PR-AUC), exporting production weights and SHAP summaries to Hugging Face Hub.
- **Zero-Hallucination Clinical Safety RAG (`src/rag_engine.py`)**: Ingests real FDA drug labels from the public **openFDA API** (`boxed_warning`, `warnings`, `adverse_reactions`, `contraindications`, `drug_interactions`), indexes them into a lightweight TF-IDF cosine store (< 3 MB, low-RAM Streamlit Cloud friendly), and enforces strict `[FDA-N]` inline citations.
- **Batch Compound Screener (`app.py`)**: Evaluates lists of candidate SMILES strings in seconds and exports screening scorecards to CSV.

## Repository Structure

```text
ai-drug-discovery-copilot/
├── app.py                                           # 3-tab Streamlit UI
├── src/
│   ├── chem_features.py                             # RDKit descriptors, Morgan FP, Lipinski, 2D SVG
│   ├── inference.py                                 # ESOL & Tox21 prediction + local SHAP
│   ├── rag_engine.py                                # Citation-backed openFDA safety RAG
│   └── hf_loader.py                                 # Hugging Face Hub artifact downloader
├── notebooks/
│   └── drug_discovery_training_pipeline.ipynb       # Full Kaggle EDA, ML benchmark, openFDA & HF upload
├── requirements.txt                                 # Pinned Python dependencies
├── packages.txt                                     # Linux system libs for Streamlit Cloud
└── .streamlit/
    ├── config.toml                                  # UI theme
    └── secrets.toml.example                         # Secrets template
```

## Quickstart (Windows `cmd`)

```bat
git clone https://github.com/manishsolanki68/ai-drug-discovery-copilot.git
cd ai-drug-discovery-copilot
python -m venv venv
venv\Scriptsctivate
pip install -r requirements.txt
streamlit run app.py
```

*Disclaimer: Built for cheminformatics research and portfolio demonstration only; not intended for clinical diagnosis or prescribing.*
