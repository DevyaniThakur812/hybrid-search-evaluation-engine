import json
import time
from pathlib import Path

from keyword_search import load_chunks
from generate_embeddings import load_model
from dense_search import load_embeddings, search


def load_benchmark():

    file_path = Path("data/processed/benchmark.json")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_dense():

    print("Loading documents...")
    chunks = load_chunks()

    print("Loading embeddings...")
    embeddings = load_embeddings()

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Chunks and embeddings do not match!")

    print("Loading embedding model...")
    model = load_model()

    benchmark = load_benchmark()

    top_k = 3

    total_recall = 0
    total_latency = 0
    hit_count = 0

    query_results = []

    for item in benchmark:

        query = item["query"]

        relevant_chunks = set(item["relevant_chunk_ids"])

        # Measure search latency
        start_time = time.perf_counter()

        results = search(
            query,
            chunks,
            embeddings,
            model,
            top_k=top_k
        )

        end_time = time.perf_counter()

        latency = (end_time - start_time) * 1000

        # Extract retrieved chunk IDs
        retrieved_chunks = [
            result["chunk_id"] for result in results
        ]

        # Find correctly retrieved chunks
        relevant_retrieved = (
            set(retrieved_chunks) & relevant_chunks
        )

        # Calculate recall
        recall = (
            len(relevant_retrieved) / len(relevant_chunks)
        )

        # Calculate hit
        hit = int(len(relevant_retrieved) > 0)

        hit_count += hit
        total_recall += recall
        total_latency += latency

        print("\nQuery:", query)
        print("Retrieved chunks:", retrieved_chunks)
        print("Relevant retrieved:", len(relevant_retrieved))
        print("Recall@3:", round(recall, 4))
        print("Latency (ms):", round(latency, 4))

        query_results.append({
            "query": query,
            "retrieved_chunks": retrieved_chunks,
            "relevant_retrieved": len(relevant_retrieved),
            "recall_at_3": recall,
            "hit_at_3": hit,
            "latency_ms": latency
        })

    total_queries = len(benchmark)

    summary = {
        "method": "Dense Vector Search",
        "total_queries": total_queries,
        "hit_rate_at_3": hit_count / total_queries,
        "average_recall_at_3": total_recall / total_queries,
        "average_latency_ms": total_latency / total_queries,
        "query_results": query_results
    }

    print("\n========== EVALUATION SUMMARY ==========")

    print("Total queries:", total_queries)
    print("Hit Rate@3:", round(summary["hit_rate_at_3"], 4))
    print("Average Recall@3:", round(summary["average_recall_at_3"], 4))
    print("Average Latency (ms):", round(summary["average_latency_ms"], 4))

    output_path = Path(
        "data/processed/dense_evaluation.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nEvaluation saved to:", output_path)


if __name__ == "__main__":
    evaluate_dense()