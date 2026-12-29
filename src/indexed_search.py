import numpy as np


def search_by_embedding(
    query_embedding,
    chunks,
    embeddings,
    index,
    top_k=3
):

    candidates = index.get_candidates(
        query_embedding
    )

    # Fall back to exact search if too few candidates
    if len(candidates) < top_k:
        candidates = list(range(len(embeddings)))

    candidate_indices = np.array(
        candidates, dtype=int
    )

    candidate_embeddings = embeddings[
        candidate_indices
    ]

    scores = candidate_embeddings @ query_embedding

    ranked_positions = np.argsort(
        -scores
    )[:top_k]

    results = []

    for position in ranked_positions:

        vector_index = candidate_indices[position]

        chunk = chunks[vector_index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "score": float(scores[position]),
            "text": chunk["text"]
        })

    return results


def search(
    query,
    chunks,
    embeddings,
    model,
    index,
    top_k=3
):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    return search_by_embedding(
        query_embedding,
        chunks,
        embeddings,
        index,
        top_k
    )