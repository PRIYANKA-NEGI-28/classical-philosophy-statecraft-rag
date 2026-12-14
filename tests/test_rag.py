"""
Verification tests for Project 5: Classical Philosophy & Statecraft Text Explorer.
"""

from __future__ import annotations

import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest import build_or_load_vectorstore
from rag import answer, NOT_FOUND_RESPONSE


def test_persistence() -> None:
    col1 = build_or_load_vectorstore()
    count1 = col1.count()
    assert count1 > 0, "ChromaDB collection should contain indexed chunks"

    t0 = time.perf_counter()
    col2 = build_or_load_vectorstore()
    elapsed = time.perf_counter() - t0
    assert col2.count() == count1, "Reloaded collection count should match"
    print(f"[PASS] Persistence verified: reloaded {count1} chunks in {elapsed:.3f}s without re-embedding.")


def test_q1_saptanga() -> None:
    res = answer(
        "According to the Saptanga theory section of the provided text, "
        "what are the seven constituent limbs (Prakritis) of a sovereign state?"
    )
    for term in ["Swamin", "Amatya", "Janapada", "Durga", "Kosha", "Danda", "Mitra"]:
        assert term in res["answer"], f"Missing expected limb: {term}"
    assert any("Page 8" in s for s in res["sources"]), f"Expected Page 8 in sources, got {res['sources']}"
    print("[PASS] Q1 verified (all 7 Prakritis + Page 8 source).")


def test_q2_plassey_not_found() -> None:
    res = answer(
        "In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?"
    )
    assert res["answer"] == NOT_FOUND_RESPONSE, f"Expected [not found], got {res['answer']}"
    assert res["sources"] == [], f"Expected empty sources, got {res['sources']}"
    print("[PASS] Q2 verified ([not found]).")


def test_q3_dutas() -> None:
    res = answer(
        "How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?"
    )
    for term in ["three", "Nisrishtarthah", "Parimitarthah", "Shasanaharah"]:
        assert term.lower() in res["answer"].lower(), f"Missing expected term: {term}"
    assert any("Page 19" in s for s in res["sources"]), f"Expected Page 19 in sources, got {res['sources']}"
    print("[PASS] Q3 verified (3 Duta categories + Page 19 source).")


def test_q4_sthitaprajna() -> None:
    res = answer(
        "What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?"
    )
    for term in ["tortoise", "kurma", "shell"]:
        assert term.lower() in res["answer"].lower(), f"Missing expected term: {term}"
    assert any("Page 36" in s for s in res["sources"]), f"Expected Page 36 in sources, got {res['sources']}"
    print("[PASS] Q4 verified (tortoise metaphor + Page 36 source).")


def test_q5_election_not_found() -> None:
    res = answer("Which political coalition won the 2024 Indian General Election?")
    assert res["answer"] == NOT_FOUND_RESPONSE, f"Expected [not found], got {res['answer']}"
    assert res["sources"] == [], f"Expected empty sources, got {res['sources']}"
    print("[PASS] Q5 verified ([not found]).")


def test_edge_cases() -> None:
    assert answer("") == {"answer": NOT_FOUND_RESPONSE, "sources": []}
    assert answer("What is the boiling point of liquid nitrogen?") == {
        "answer": NOT_FOUND_RESPONSE,
        "sources": [],
    }
    print("[PASS] Edge cases verified (empty query + unrelated query).")


if __name__ == "__main__":
    test_persistence()
    test_q1_saptanga()
    test_q2_plassey_not_found()
    test_q3_dutas()
    test_q4_sthitaprajna()
    test_q5_election_not_found()
    test_edge_cases()
    print("\nALL TESTS PASSED!")
