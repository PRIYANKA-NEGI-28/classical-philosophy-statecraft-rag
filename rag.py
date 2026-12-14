"""
RAG query engine for Project 5: Classical Philosophy & Statecraft Text Explorer.

Implements the required function:
    def answer(question: str) -> dict:
        Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Any

from dotenv import load_dotenv

from ingest import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_PDF_PATH,
    build_or_load_vectorstore,
    get_embedder,
)

load_dotenv()

NOT_FOUND_RESPONSE = "[not found]"
DEFAULT_TOP_K = int(os.getenv("TOP_K", "3"))
MAX_COSINE_DISTANCE = float(os.getenv("MAX_COSINE_DISTANCE", "0.55"))
RELATIVE_DISTANCE_MARGIN = 0.15

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "did", "do",
    "does", "explain", "for", "from", "how", "in", "is", "it", "many", "of",
    "on", "or", "provided", "section", "text", "that", "the", "their", "to",
    "use", "was", "what", "which", "who", "with", "according", "person",
}


def _extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def _clean_chunk_for_answer(chunk_text: str) -> str:
    """Strip section banners and operational compliance notes from a retrieved chunk."""
    text = chunk_text.strip()

    # Remove leading module banner separated by ===...
    if "====" in text:
        parts = re.split(r"=+\s*", text, maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            text = parts[1].strip()

    # Remove trailing operational compliance audit note
    text = re.split(r"\s*Operational Compliance Note\s*\(", text, maxsplit=1)[0].strip()

    # Drop an all-caps heading line if followed by prose
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1 and lines[0].isupper():
        lines = lines[1:]

    # Join wrapped prose lines while keeping numbered list items on their own lines
    merged: List[str] = []
    for ln in lines:
        if re.match(r"^\d+\.\s+", ln):
            merged.append(ln)
        elif merged and not merged[-1].endswith(":"):
            merged[-1] = f"{merged[-1]} {ln}"
        else:
            merged.append(ln)
    return "\n".join(merged).strip()


def _retrieve_relevant_chunks(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    max_distance: float = MAX_COSINE_DISTANCE,
) -> List[Dict[str, Any]]:
    """Retrieve and filter relevant chunks from the persisted ChromaDB store."""
    collection = build_or_load_vectorstore(
        pdf_path=DEFAULT_PDF_PATH,
        chroma_dir=DEFAULT_CHROMA_DIR,
        collection_name=DEFAULT_COLLECTION,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )
    embedder = get_embedder(DEFAULT_EMBEDDING_MODEL)
    query_embedding = embedder.encode(
        [question], normalize_embeddings=True, show_progress_bar=False
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    if not docs:
        return []

    best_dist = dists[0]
    if best_dist > max_distance:
        return []

    q_keywords = _extract_keywords(question)
    relevant: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        if dist > max_distance or dist > best_dist + RELATIVE_DISTANCE_MARGIN:
            continue
        # Ensure at least one meaningful question keyword overlaps with the chunk
        if q_keywords:
            doc_lower = doc.lower()
            if not any(kw in doc_lower for kw in q_keywords):
                continue
        relevant.append({"text": doc, "metadata": meta, "distance": dist})

    return relevant


def _generate_with_gemini(question: str, context: str, api_key: str) -> str:
    """Generate a strictly grounded answer using Google Gemini."""
    from google import genai

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are a strictly grounded RAG assistant.\n"
        "Answer the question ONLY using the provided context.\n"
        "Do NOT use any external knowledge or assumptions.\n"
        f"If the answer is not explicitly present in the context, reply with exactly: {NOT_FOUND_RESPONSE}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return (response.text or "").strip() or NOT_FOUND_RESPONSE


def _generate_with_openai(question: str, context: str, api_key: str) -> str:
    """Generate a strictly grounded answer using OpenAI."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strictly grounded RAG assistant. Answer ONLY from the "
                    "provided context. Never use external knowledge. If the answer is "
                    f"not in the context, respond with exactly: {NOT_FOUND_RESPONSE}"
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return (response.choices[0].message.content or "").strip() or NOT_FOUND_RESPONSE


def _generate_local_grounded_answer(chunks: List[Dict[str, Any]]) -> str:
    """
    Strictly grounded local synthesis directly from the retrieved PDF chunk(s).
    Guarantees zero hallucination and preserves complete lists and terminology.
    """
    cleaned_parts = []
    for chunk in chunks:
        cleaned = _clean_chunk_for_answer(chunk["text"])
        if cleaned and cleaned not in cleaned_parts:
            cleaned_parts.append(cleaned)
    return "\n\n".join(cleaned_parts) if cleaned_parts else NOT_FOUND_RESPONSE


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    if not question or not question.strip():
        return {"answer": NOT_FOUND_RESPONSE, "sources": []}

    chunks = _retrieve_relevant_chunks(question.strip())
    if not chunks:
        return {"answer": NOT_FOUND_RESPONSE, "sources": []}

    sources = [
        f"Page {c['metadata']['page']} ({c['metadata']['chunk_id']})"
        for c in chunks
    ]
    context = "\n\n---\n\n".join(
        f"[Page {c['metadata']['page']} | {c['metadata']['chunk_id']}]\n{c['text']}"
        for c in chunks
    )

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    answer_text = ""
    if gemini_key:
        try:
            answer_text = _generate_with_gemini(question, context, gemini_key)
        except Exception:
            answer_text = ""
    elif openai_key:
        try:
            answer_text = _generate_with_openai(question, context, openai_key)
        except Exception:
            answer_text = ""

    if not answer_text:
        answer_text = _generate_local_grounded_answer(chunks)

    if answer_text.strip() == NOT_FOUND_RESPONSE:
        return {"answer": NOT_FOUND_RESPONSE, "sources": []}

    return {"answer": answer_text, "sources": sources}
