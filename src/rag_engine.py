"""Citation-backed FDA Clinical Safety RAG assistant supporting Gemini 3.5 and Groq."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from sklearn.metrics.pairwise import cosine_similarity


def extract_text_content(content: Any) -> str:
    """Safely extract plain text from string or list-of-dict LangChain/Gemini responses."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def get_llm(provider: str = "gemini", api_key: str | None = None, model_name: str | None = None):
    provider = provider.lower().strip()
    if provider == "groq":
        from langchain_groq import ChatGroq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Missing GROQ_API_KEY.")
        return ChatGroq(
            api_key=key,
            model=model_name or "llama-3.3-70b-versatile",
            temperature=0.1,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Missing GOOGLE_API_KEY / GEMINI_API_KEY.")
    return ChatGoogleGenerativeAI(
        google_api_key=key,
        model=model_name or "gemini-3.5-flash-lite",
        temperature=0.1,
    )


def retrieve_fda_chunks(
    query: str,
    fda_chunks: list[dict[str, Any]],
    fda_index: dict[str, Any],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    vectorizer = fda_index["vectorizer"]
    matrix = fda_index["matrix"]
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).ravel()
    top_idx = np.argsort(scores)[::-1][:top_k]

    results: list[dict[str, Any]] = []
    for idx in top_idx:
        score = float(scores[idx])
        if score <= 0.0:
            continue
        chunk = dict(fda_chunks[int(idx)])
        chunk["score"] = round(score, 4)
        results.append(chunk)
    return results


def answer_clinical_safety_question(
    question: str,
    fda_chunks: list[dict[str, Any]],
    fda_index: dict[str, Any],
    provider: str = "gemini",
    api_key: str | None = None,
    model_name: str | None = None,
    compound_context: dict[str, Any] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    retrieved = retrieve_fda_chunks(question, fda_chunks, fda_index, top_k=top_k)
    if not retrieved:
        return {
            "answer": (
                "No matching FDA drug label excerpts were found in the indexed corpus for this query. "
                "Try naming a drug class, organ system (e.g., hepatotoxicity, renal, bleeding), or active ingredient."
            ),
            "citations": [],
        }

    context_blocks = []
    for i, doc in enumerate(retrieved, start=1):
        tag = f"[FDA-{i}: {doc['drug_name']} | {doc['section']}]"
        context_blocks.append(f"{tag}\n{doc['text']}")
    joined_context = "\n\n".join(context_blocks)

    compound_note = ""
    if compound_context:
        compound_note = (
            f"\nActive Compound Screened in Lab: SMILES={compound_context.get('smiles')} | "
            f"Predicted Toxicity Risk={compound_context.get('toxicity_probability', 0)*100:.1f}% "
            f"({compound_context.get('toxicity_band')}) | "
            f"Predicted LogS={compound_context.get('predicted_log_s')} ({compound_context.get('solubility_class')}).\n"
        )

    sys_prompt = (
        "You are a Clinical Pharmacology & Drug Safety Research Assistant. "
        "Answer ONLY using the verified FDA Drug Label excerpts provided below. "
        "Attach exact inline citations like [FDA-1], [FDA-2] right after every factual claim. "
        "If the excerpts do not cover a detail, state clearly that it is not present in the retrieved FDA labels. "
        "Include a brief reminder that this output is for research and educational use, not clinical prescribing advice."
    )
    user_msg = f"{compound_note}\nRetrieved FDA Label Excerpts:\n{joined_context}\n\nResearcher Question: {question}"

    llm = get_llm(provider=provider, api_key=api_key, model_name=model_name)
    resp = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_msg)])
    answer_text = extract_text_content(resp.content)
    return {"answer": answer_text, "citations": retrieved}
