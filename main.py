"""
Entry point for Project 5: Classical Philosophy & Statecraft Text Explorer.

Runs all five assessment questions against the persisted ChromaDB RAG pipeline,
prints formatted results, and saves them to outputs/results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ingest import build_or_load_vectorstore
from rag import answer

ASSESSMENT_QUESTIONS = [
    (
        "Q1",
        "According to the Saptanga theory section of the provided text, what are "
        "the seven constituent limbs (Prakritis) of a sovereign state?",
    ),
    (
        "Q2",
        "In which year was the Battle of Plassey fought between the British East "
        "India Company and the Nawab of Bengal?",
    ),
    (
        "Q3",
        "How many categories of envoys (Dutas) are identified in the text "
        "according to their level of authority, and what are their designations?",
    ),
    (
        "Q4",
        "What metaphor does Chapter 2 of the provided text use to explain how a "
        "person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?",
    ),
    (
        "Q5",
        "Which political coalition won the 2024 Indian General Election?",
    ),
]


def run_assessment() -> None:
    collection = build_or_load_vectorstore()
    print("=" * 78)
    print("PROJECT 5: CLASSICAL PHILOSOPHY & STATECRAFT TEXT EXPLORER (RAG SYSTEM)")
    print(f"Vector Store: ChromaDB (persisted chunks: {collection.count()})")
    print("=" * 78)

    results = []
    for qid, question in ASSESSMENT_QUESTIONS:
        result = answer(question)
        results.append(
            {
                "id": qid,
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
            }
        )
        print(f"\n{qid}: {question}")
        print("-" * 78)
        print(f"Answer:\n{result['answer']}")
        print(f"Sources: {result['sources']}")

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"Saved structured outputs to {out_path}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classical Philosophy & Statecraft Text Explorer (RAG)"
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        default=None,
        help="Ask a single custom question instead of running Q1-Q5.",
    )
    args = parser.parse_args()

    if args.question:
        result = answer(args.question)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        run_assessment()


if __name__ == "__main__":
    main()
