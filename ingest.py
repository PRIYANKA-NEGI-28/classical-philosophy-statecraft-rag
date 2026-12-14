"""
PDF ingestion, text chunking, embedding generation, and persistent ChromaDB indexing
for Project 5: Classical Philosophy & Statecraft Text Explorer.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

DEFAULT_PDF_PATH = os.getenv(
    "PDF_PATH", "data/arthashastra_and_gita_compendium_50p.pdf"
)
DEFAULT_CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
DEFAULT_COLLECTION = os.getenv(
    "CHROMA_COLLECTION", "classical_philosophy_statecraft"
)
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

_EMBEDDER_CACHE: Dict[str, SentenceTransformer] = {}


def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model (offline-first)."""
    if model_name not in _EMBEDDER_CACHE:
        try:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(
                model_name, local_files_only=True
            )
        except Exception:
            _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


def clean_page_text(raw_text: str) -> str:
    """Remove repetitive page header/footer lines while preserving all body text."""
    lines = []
    for line in (raw_text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(
            "Compendium of Classical Statecraft & Philosophy: Arthashastra & Gita Selections"
        ):
            continue
        if re.match(r"^Document Page \d+ of \d+$", stripped):
            continue
        if re.match(
            r"^Page \d+ of \d+ \| Confidential Assessment Corpus", stripped
        ):
            continue
        lines.append(stripped)
    return "\n".join(lines).strip()


def load_and_chunk_pdf(
    pdf_path: str = DEFAULT_PDF_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Load the assigned PDF page by page and split into overlapping chunks."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Assigned PDF not found at: {path.resolve()}")

    reader = PdfReader(str(path))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = clean_page_text(page.extract_text() or "")
        if not cleaned:
            continue
        page_chunks = splitter.split_text(cleaned)
        for idx, text in enumerate(page_chunks):
            chunk_id = f"page_{page_num}_chunk_{idx}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": text,
                    "metadata": {
                        "page": page_num,
                        "chunk_id": chunk_id,
                        "source": path.name,
                    },
                }
            )
    return chunks


def build_or_load_vectorstore(
    pdf_path: str = DEFAULT_PDF_PATH,
    chroma_dir: str = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    force_rebuild: bool = False,
) -> chromadb.Collection:
    """
    Create or reload the persistent ChromaDB collection.
    If the persisted collection already contains vectors and force_rebuild is False,
    it is reloaded directly without regenerating embeddings.
    """
    client = chromadb.PersistentClient(path=chroma_dir)

    if force_rebuild:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0 and not force_rebuild:
        return collection

    chunks = load_and_chunk_pdf(pdf_path=pdf_path)
    embedder = get_embedder(embedding_model)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    ).tolist()

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c["metadata"] for c in chunks],
    )
    return collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest the assigned PDF into a persistent ChromaDB vector store."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the ChromaDB index from scratch.",
    )
    args = parser.parse_args()

    collection = build_or_load_vectorstore(force_rebuild=args.rebuild)
    print(
        f"ChromaDB ready at '{DEFAULT_CHROMA_DIR}' "
        f"(collection='{DEFAULT_COLLECTION}', total_chunks={collection.count()})."
    )


if __name__ == "__main__":
    main()
