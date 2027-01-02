import json

import numpy as np
import pytest

from pydantic import ValidationError

from chunker import create_chunks
from rrf import reciprocal_rank_fusion
from schemas import GeneratedAnswer, Citation
from evaluate import calculate_metrics
from dense_search import load_embeddings
from faiss_search import load_index


# ==========================================
# CHUNKING TESTS
# ==========================================

def test_chunk_size_and_overlap():

    text = "".join(
        f"{i:04d}" for i in range(250)
    )

    documents = [{
        "filename": "example.txt",
        "page_number": None,
        "text": text
    }]

    chunks = create_chunks(documents)

    assert len(chunks) == 3

    assert len(chunks[0]["text"]) == 500

    assert chunks[0]["text"][-100:] == (
        chunks[1]["text"][:100]
    )

    assert chunks[1]["text"][-100:] == (
        chunks[2]["text"][:100]
    )


def test_chunk_metadata():

    documents = [{
        "filename": "sample.txt",
        "page_number": 1,
        "text": "Python supports functions."
    }]

    chunks = create_chunks(documents)

    assert chunks[0]["chunk_id"] == "sample_chunk_0001"
    assert chunks[0]["filename"] == "sample.txt"
    assert chunks[0]["page_number"] == 1


def test_empty_document():

    documents = [{
        "filename": "empty.txt",
        "page_number": None,
        "text": "   "
    }]

    assert create_chunks(documents) == []


# ==========================================
# RRF TESTS
# ==========================================

def test_rrf_ranking():

    rankings = [
        [
            {"chunk_id": "A"},
            {"chunk_id": "B"}
        ],
        [
            {"chunk_id": "C"},
            {"chunk_id": "B"}
        ]
    ]

    results = reciprocal_rank_fusion(
        rankings, k=60, top_k=3
    )

    assert results[0]["chunk_id"] == "B"

    assert results[0]["score"] == pytest.approx(
        2 / 62
    )

    assert len(results) == 3


def test_rrf_top_k():

    results = reciprocal_rank_fusion(
        [[
            {"chunk_id": "A"},
            {"chunk_id": "B"}
        ]],
        top_k=1
    )

    assert len(results) == 1


def test_rrf_empty_rankings():

    assert reciprocal_rank_fusion([]) == []


# ==========================================
# PYDANTIC VALIDATION TESTS
# ==========================================

def test_valid_generated_answer():

    answer = GeneratedAnswer(
        answer="Python supports inheritance.",
        answer_found=True,
        cited_chunk_ids=["chunk_001"],
        confidence=0.9
    )

    assert answer.answer_found is True


def test_answer_without_citations():

    with pytest.raises(ValidationError):

        GeneratedAnswer(
            answer="Python supports inheritance.",
            answer_found=True,
            cited_chunk_ids=[],
            confidence=0.9
        )


def test_unsupported_answer_with_citations():

    with pytest.raises(ValidationError):

        GeneratedAnswer(
            answer="Answer not found.",
            answer_found=False,
            cited_chunk_ids=["chunk_001"],
            confidence=0.0
        )


def test_invalid_confidence():

    with pytest.raises(ValidationError):

        GeneratedAnswer(
            answer="Example answer",
            answer_found=True,
            cited_chunk_ids=["chunk_001"],
            confidence=1.5
        )


def test_invalid_citation_fields():

    with pytest.raises(ValidationError):

        Citation(
            chunk_id="chunk_001",
            filename="example.txt",
            retrieval_score=0.8,
            unknown_field="invalid"
        )


# ==========================================
# EVALUATION METRIC TESTS
# ==========================================

def test_retrieval_metrics():

    retrieved = ["wrong", "A", "B", "C"]

    relevant = ["A", "B", "C"]

    metrics = calculate_metrics(
        retrieved, relevant
    )

    assert metrics["hit_at_3"] == 1

    assert metrics["recall_at_3"] == pytest.approx(
        2 / 3
    )

    assert metrics["recall_at_10"] == 1.0

    assert metrics["reciprocal_rank"] == 0.5


def test_no_relevant_results():

    metrics = calculate_metrics(
        ["X", "Y", "Z"],
        ["A", "B"]
    )

    assert metrics["hit_at_3"] == 0
    assert metrics["recall_at_3"] == 0
    assert metrics["recall_at_10"] == 0
    assert metrics["reciprocal_rank"] == 0


# ==========================================
# FAISS INTEGRATION TEST
# ==========================================

def test_faiss_flat_index():

    embeddings = load_embeddings()

    index = load_index(
        embeddings, "flat"
    )

    assert index.ntotal == len(embeddings)

    assert index.d == embeddings.shape[1]

    scores, indices = index.search(
        embeddings[:1], 3
    )

    expected_scores = np.sort(
        embeddings @ embeddings[0]
    )[-3:][::-1]

    np.testing.assert_allclose(
        scores[0],
        expected_scores,
        atol=1e-5
    )


# ==========================================
# BENCHMARK DATA INTEGRITY
# ==========================================

def test_benchmark_chunk_ids():

    with open(
        "data/processed/chunks.json",
        encoding="utf-8"
    ) as file:
        chunks = json.load(file)

    with open(
        "data/processed/benchmark_v2.json",
        encoding="utf-8"
    ) as file:
        benchmark = json.load(file)

    valid_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    assert len(valid_ids) == len(chunks)

    for item in benchmark:

        assert item["verified"]

        if item["answerable"]:

            assert item["relevant_chunk_ids"]

            assert set(
                item["relevant_chunk_ids"]
            ).issubset(valid_ids)

        else:

            assert not item["relevant_chunk_ids"]