import json
import time
import numpy as np

from lsh_index import LSHIndex
from indexed_search import search_by_embedding


with open(
    "data/processed/chunks.json",
    encoding="utf-8"
) as file:
    chunks = json.load(file)


embeddings = np.load(
    "data/processed/embeddings.npy"
)

index = LSHIndex.load()

index.validate_embeddings(embeddings)

assert len(chunks) == len(embeddings)

top_k = 3

recalls = []
candidate_counts = []
exact_latencies = []
indexed_latencies = []
fallbacks = 0


for query_embedding in embeddings:

    start = time.perf_counter()

    scores = embeddings @ query_embedding

    exact_indices = np.argsort(-scores)[:top_k]

    exact_ids = {
        chunks[i]["chunk_id"]
        for i in exact_indices
    }

    exact_latencies.append(
        (time.perf_counter() - start) * 1000
    )

    candidates = index.get_candidates(
        query_embedding
    )

    if len(candidates) < top_k:
        fallbacks += 1
        candidate_counts.append(len(embeddings))
    else:
        candidate_counts.append(len(candidates))

    start = time.perf_counter()

    results = search_by_embedding(
        query_embedding,
        chunks,
        embeddings,
        index,
        top_k
    )

    indexed_latencies.append(
        (time.perf_counter() - start) * 1000
    )

    retrieved_ids = {
        result["chunk_id"]
        for result in results
    }

    recall = len(
        exact_ids & retrieved_ids
    ) / top_k

    recalls.append(recall)


summary = {
    "total_queries": len(embeddings),
    "ann_recall_at_3": float(np.mean(recalls)),
    "average_candidates": float(
        np.mean(candidate_counts)
    ),
    "average_candidate_reduction_percent": float(
        (1 - np.mean(candidate_counts)
         / len(embeddings)) * 100
    ),
    "exact_latency_ms": float(
        np.mean(exact_latencies)
    ),
    "indexed_latency_ms": float(
        np.mean(indexed_latencies)
    ),
    "exact_fallbacks": fallbacks
}


print("\n========== LSH EVALUATION ==========")

for key, value in summary.items():
    print(key, ":", round(value, 4))


with open(
    "data/processed/lsh_evaluation.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(summary, file, indent=4)


print("\nEvaluation saved successfully!")