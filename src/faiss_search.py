import faiss
import numpy as np
from pathlib import Path

from lsh_index import embedding_fingerprint


def load_index(embeddings, index_type="hnsw"):

    if index_type not in ["flat", "hnsw"]:
        raise ValueError("Invalid index type")

    directory = Path("data/processed/faiss_index")

    fingerprint = (
        directory / "fingerprint.txt"
    ).read_text().strip()

    if fingerprint != embedding_fingerprint(embeddings):
        raise ValueError("Rebuild the FAISS indexes")

    index = faiss.read_index(
        str(directory / f"{index_type}.index")
    )

    if index.ntotal != len(embeddings):
        raise ValueError("Vector count mismatch")

    if index.d != embeddings.shape[1]:
        raise ValueError("Dimension mismatch")

    if index_type == "hnsw":
        index.hnsw.efSearch = 64

    return index


def search_by_embedding(
    query_embedding,
    chunks,
    index,
    top_k=3
):

    query_vector = np.asarray(
        query_embedding,
        dtype=np.float32
    ).reshape(1, -1)

    scores, indices = index.search(
        query_vector, top_k
    )

    results = []

    for score, vector_index in zip(
        scores[0], indices[0]
    ):

        if vector_index < 0:
            continue

        chunk = chunks[vector_index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "score": float(score),
            "text": chunk["text"]
        })

    return results


def search(
    query,
    chunks,
    index,
    model,
    top_k=3
):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    return search_by_embedding(
        query_embedding,
        chunks,
        index,
        top_k
    )