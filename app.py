"""Streamlit UI for the AI Drug Discovery & Clinical Safety Co-Pilot."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.chem_features import SAMPLE_DRUGS, render_molecule_svg
from src.hf_loader import load_all_artifacts
from src.inference import batch_screen_smiles, predict_compound
from src.rag_engine import answer_clinical_safety_question

load_dotenv()

st.set_page_config(
    page_title="AI Drug Discovery & Clinical Safety Co-Pilot",
    page_icon="🧬",
    layout="wide",
)


def get_secret(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


@st.cache_resource
def load_bundle(hf_repo: str):
    return load_all_artifacts(
        repo_id=hf_repo or None,
        hf_token=get_secret("HF_TOKEN") or None,
    )


def render_toxicity_gauge(prob_pct: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": "Predicted Clinical Toxicity Risk (Tox21)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0F766E"},
                "steps": [
                    {"range": [0, 30], "color": "#DCFCE7"},
                    {"range": [30, 55], "color": "#FEF3C7"},
                    {"range": [55, 100], "color": "#FEE2E2"},
                ],
                "threshold": {"line": {"color": "#DC2626", "width": 3}, "thickness": 0.75, "value": 55},
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox("LLM Provider", ["gemini", "groq"], index=0)
    default_model = "gemini-3.5-flash-lite" if provider == "gemini" else "llama-3.3-70b-versatile"
    model_name = st.text_input("Model Name", value=default_model)

    secret_key_name = "GOOGLE_API_KEY" if provider == "gemini" else "GROQ_API_KEY"
    api_key = st.text_input(
        f"{provider.title()} API Key",
        value=get_secret(secret_key_name),
        type="password",
        help="Loaded automatically from Streamlit Secrets when deployed.",
    )
    hf_repo = st.text_input(
        "Hugging Face Repo ID",
        value=get_secret("HF_REPO_ID", "manishsolanki68/drug-discovery-safety-models"),
    )

    st.divider()
    st.caption("Quick Sample Compounds")
    selected_drug = st.selectbox("Load known drug SMILES", list(SAMPLE_DRUGS.keys()), index=0)
    if st.button("Load Selected SMILES", use_container_width=True):
        st.session_state["active_smiles"] = SAMPLE_DRUGS[selected_drug]
        st.session_state["active_drug_name"] = selected_drug

    st.divider()
    st.caption("Research & educational prototype only—not for clinical prescribing or medical decisions.")


st.title("AI Drug Discovery & Clinical Safety Co-Pilot")
st.caption("Cheminformatics ML (RDKit + XGBoost + SHAP) paired with Citation-Backed OpenFDA Safety RAG")

bundle = load_bundle(hf_repo)
if not bundle.get("ready"):
    st.error(bundle.get("error", "Could not load Hugging Face artifacts."))
    st.stop()

meta = bundle["metadata"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Tox21 CV ROC-AUC", f"{meta.get('tox21_cv_roc_auc', 0):.4f}")
m2.metric("ESOL CV RMSE (LogS)", f"{meta.get('esol_cv_rmse', 0):.3f}")
m3.metric("Indexed FDA Safety Chunks", f"{len(bundle['fda_chunks']):,}")
m4.metric("Artifact Source", bundle["source"])

tab_lab, tab_rag, tab_batch = st.tabs(
    [
        "1. Molecular Property & Toxicity Lab",
        "2. FDA Clinical Safety Co-Pilot (RAG)",
        "3. Batch SMILES Screener",
    ]
)

with tab_lab:
    default_smiles = st.session_state.get("active_smiles", SAMPLE_DRUGS["Aspirin"])
    smiles_input = st.text_input("Enter Molecule SMILES String:", value=default_smiles)

    if st.button("Analyze Molecule", type="primary") or "last_prediction" not in st.session_state:
        try:
            st.session_state["last_prediction"] = predict_compound(
                smiles_input,
                bundle["esol_model"],
                bundle["tox21_model"],
                compute_local_shap=True,
            )
        except Exception as exc:
            st.error(f"Could not parse SMILES: {exc}")

    pred = st.session_state.get("last_prediction")
    if pred:
        left_col, right_col = st.columns([1.05, 1.25])
        with left_col:
            st.subheader("2D Molecular Structure")
            svg_markup = render_molecule_svg(pred["smiles"], width=430, height=270)
            st.markdown(
                f'<div style="background:#ffffff;border:1px solid #e5e7eb;border-radius:10px;padding:8px;text-align:center;">{svg_markup}</div>',
                unsafe_allow_html=True,
            )
            st.subheader("Lipinski's Rule of Five")
            lip = pred["lipinski"]
            if lip["passes_lipinski"]:
                st.success(lip["verdict"])
            else:
                st.warning(lip["verdict"])
            for rule_label, passed in lip["rules"].items():
                st.write(f"{'✅' if passed else '❌'} {rule_label}")

        with right_col:
            st.plotly_chart(
                render_toxicity_gauge(round(pred["toxicity_probability"] * 100, 1)),
                use_container_width=True,
            )
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("Predicted Solubility (LogS)", f"{pred['predicted_log_s']}")
            c_b.metric("Solubility Class", pred["solubility_class"])
            c_c.metric("QED Drug-Likeness", f"{pred['descriptors']['QED']:.3f}")

            shap_df = pred.get("local_shap")
            if isinstance(shap_df, pd.DataFrame) and not shap_df.empty:
                st.subheader("SHAP Toxicity Risk Drivers (Local Explanation)")
                fig_shap = px.bar(
                    shap_df.head(8).iloc[::-1],
                    x="SHAP_Impact",
                    y="Feature",
                    orientation="h",
                    color=shap_df.head(8).iloc[::-1]["SHAP_Impact"] > 0,
                    color_discrete_map={True: "#DC2626", False: "#0F766E"},
                    labels={"color": "Increases Risk"},
                )
                fig_shap.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_shap, use_container_width=True)

        with st.expander("Full RDKit Physicochemical Descriptors"):
            st.dataframe(pd.DataFrame([pred["descriptors"]]), use_container_width=True)

with tab_rag:
    st.subheader("Citation-Backed FDA Drug Safety Q&A")
    sample_qs = [
        "What are the known hepatotoxicity (liver) risks and warnings across indexed FDA labels?",
        "What gastrointestinal bleeding or NSAID contraindications are listed for aspirin or ibuprofen?",
        "What lactic acidosis warnings and renal contraindications apply to metformin?",
    ]
    q_col1, q_col2, q_col3 = st.columns(3)
    for col, q_text, idx in zip([q_col1, q_col2, q_col3], sample_qs, range(3)):
        if col.button(q_text[:52] + "...", key=f"rag_sample_{idx}", use_container_width=True):
            st.session_state["active_rag_q"] = q_text

    rag_question = st.text_input(
        "Ask a clinical safety, contraindication, or adverse-event question:",
        value=st.session_state.get("active_rag_q", ""),
        placeholder="e.g., What are the hepatotoxicity warnings or drug interactions for acetaminophen?",
    )
    if st.button("Query FDA Safety Labels", type="primary"):
        if not api_key:
            st.warning(f"Please add your {provider.title()} API key in the sidebar or Streamlit Secrets.")
        elif rag_question.strip():
            with st.spinner("Retrieving FDA label excerpts and generating cited response..."):
                rag_res = answer_clinical_safety_question(
                    question=rag_question.strip(),
                    fda_chunks=bundle["fda_chunks"],
                    fda_index=bundle["fda_index"],
                    provider=provider,
                    api_key=api_key,
                    model_name=model_name,
                    compound_context=st.session_state.get("last_prediction"),
                )
            st.markdown(rag_res["answer"])
            if rag_res["citations"]:
                with st.expander(f"Verified Source Citations ({len(rag_res['citations'])} FDA Label Excerpts)"):
                    for i, cit in enumerate(rag_res["citations"], start=1):
                        st.markdown(
                            f"**[FDA-{i}] {cit['drug_name']} — `{cit['section']}`** *(relevance: {cit['score']})*"
                        )
                        st.caption(cit["text"])

with tab_batch:
    st.subheader("Screen Multiple Candidate Molecules")
    default_batch = "\n".join(list(SAMPLE_DRUGS.values())[:6])
    batch_text = st.text_area("Paste one SMILES string per line:", value=default_batch, height=160)
    if st.button("Run Batch Screening", type="primary"):
        lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
        df_batch = batch_screen_smiles(lines, bundle["esol_model"], bundle["tox21_model"])
        st.dataframe(df_batch, use_container_width=True)
        st.download_button(
            "Download Screening Results CSV",
            data=df_batch.to_csv(index=False).encode("utf-8"),
            file_name="compound_screening_results.csv",
            mime="text/csv",
        )
