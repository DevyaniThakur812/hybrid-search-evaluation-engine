import json
import time
import numpy as np
import faiss

from lsh_index import LSHIndex
from faiss_search import load_index


faiss.omp_set_num_threads(1)

embeddings = np.load(
    "data/processed/embeddings.npy"
)

lsh = LSHIndex.load()
lsh.validate_embeddings(embeddings)

flat = load_index(embeddings, "flat")
hnsw = load_index(embeddings, "hnsw")

TOP_K = 3
REPEATS = 5


def numpy_search(query):

    scores = embeddings @ query

    return np.argsort(-scores)[:TOP_K]


def lsh_search(query):

    candidates = lsh.get_candidates(query)

    if len(candidates) < TOP_K:
        return numpy_search(query)

    candidates = np.asarray(candidates)

    scores = embeddings[candidates] @ query

    positions = np.argsort(-scores)[:TOP_K]

    return candidates[positions]


def faiss_search(query, index):

    query = np.asarray(
        query, dtype=np.float32
    ).reshape(1, -1)

    _, indices = index.search(query, TOP_K)

    return indices[0]


methods = {
    "NumPy Exact": numpy_search,
    "Custom LSH": lsh_search,
    "FAISS Flat": lambda q: faiss_search(q, flat),
    "FAISS HNSW": lambda q: faiss_search(q, hnsw)
}

ground_truth = [
    set(numpy_search(query))
    for query in embeddings
]

summary = []

for name, search_function in methods.items():

    recalls = []
    latencies = []

    # Warm-up
    for query in embeddings[:10]:
        search_function(query)

    for i, query in enumerate(embeddings):

        for _ in range(REPEATS):

            start = time.perf_counter()

            retrieved = search_function(query)

            latency = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(latency)

        recall = len(
            ground_truth[i] & set(retrieved)
        ) / TOP_K

        recalls.append(recall)

    result = {
        "method": name,
        "ann_recall_at_3": float(np.mean(recalls)),
        "average_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        )
    }

    summary.append(result)


print("\n========== VECTOR INDEX COMPARISON ==========")

print(
    f"{'Method':<20}"
    f"{'Recall@3':>12}"
    f"{'Mean ms':>12}"
    f"{'P95 ms':>12}"
)

for result in summary:

    print(
        f"{result['method']:<20}"
        f"{result['ann_recall_at_3']:>12.4f}"
        f"{result['average_latency_ms']:>12.4f}"
        f"{result['p95_latency_ms']:>12.4f}"
    )


with open(
    "data/processed/vector_index_comparison.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump({
        "total_queries": len(embeddings),
        "top_k": TOP_K,
        "repeats": REPEATS,
        "results": summary
    }, file, indent=4)


print("\nComparison saved successfully!")