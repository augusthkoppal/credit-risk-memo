"""Tests for retrieval and end-to-end memo generation via the mock provider."""

import os

from credit_memo.models import Borrower
from credit_memo.generator import generate_memo
from credit_memo.retrieval import ReferenceRetriever, Chunk

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(REPO_ROOT, "data", "sample_borrowers")
REFERENCE = os.path.join(REPO_ROOT, "data", "reference_docs")


def test_retriever_finds_relevant_chunk():
    chunks = [
        Chunk(source="a.md", text="The minimum DSCR for commercial term loans is 1.25x."),
        Chunk(source="b.md", text="Office holiday party scheduling and catering options."),
    ]
    r = ReferenceRetriever(chunks)
    hits = r.retrieve("what is the dscr policy minimum", k=1)
    assert len(hits) == 1
    assert "DSCR" in hits[0].text


def test_retriever_empty_folder_returns_nothing():
    r = ReferenceRetriever.from_folder("/path/that/does/not/exist")
    assert r.retrieve("anything") == []


def test_end_to_end_healthy_borrower_mock():
    b = Borrower.from_json(os.path.join(SAMPLES, "healthy_manufacturer.json"))
    memo = generate_memo(b, provider_name="mock", reference_folder=REFERENCE)
    assert memo.borrower_name == "Meridian Precision Components, Inc."
    assert memo.provider_used == "mock"
    assert "Credit Risk Memo" in memo.memo_markdown
    # Healthy borrower should carry few or no flags -> not HIGH
    assert memo.recommendation in ("LOW", "MODERATE")


def test_end_to_end_distressed_borrower_mock():
    b = Borrower.from_json(os.path.join(SAMPLES, "distressed_retailer.json"))
    memo = generate_memo(b, provider_name="mock", reference_folder=REFERENCE)
    # Distressed borrower should accumulate multiple flags -> elevated/high
    assert len(memo.flagged_risks) >= 3
    assert memo.recommendation in ("ELEVATED", "HIGH")


def test_all_sample_files_load_and_run():
    for fname in os.listdir(SAMPLES):
        if not fname.endswith(".json"):
            continue
        b = Borrower.from_json(os.path.join(SAMPLES, fname))
        memo = generate_memo(b, provider_name="mock", reference_folder=REFERENCE)
        assert memo.memo_markdown
        assert memo.model_used
