
import json
import time
import statistics
from pathlib import Path

from keyword_search import load_chunks, build_bm25, search


def load_benchmark():

    file_path = Path("data/processed/benchmark.json")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate(chunks, bm25, benchmark, top_k=3):

    hit_count = 0
    recall_scores = []
    latencies = []

    for item in benchmark:

        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])

        start_time = time.perf_counter()

        results = search(
            query,
            chunks,
            bm25,
            top_k=top_k
        )

        end_time = time.perf_counter()

        latency = end_time - start_time
        latencies.append(latency)

        retrieved_ids = {
            result["chunk_id"]
            for result in results
        }

        relevant_retrieved = retrieved_ids.intersection(
            relevant_ids
        )

        if relevant_retrieved:
            hit_count += 1

        recall = (
            len(relevant_retrieved) / len(relevant_ids)
            if relevant_ids else 0
        )

        recall_scores.append(recall)

        print("\nQuery:", query)
        print("Retrieved:", list(retrieved_ids))
        print("Relevant retrieved:", len(relevant_retrieved))
        print(f"Recall@{top_k}:", round(recall, 4))
        print("Latency:", round(latency * 1000, 3), "ms")

    hit_rate = hit_count / len(benchmark)

    average_recall = statistics.mean(recall_scores)

    average_latency = statistics.mean(latencies)

    print("\n========== BM25 EVALUATION ==========")

    print("Total queries:", len(benchmark))
    print(f"Hit Rate@{top_k}:", round(hit_rate, 4))
    print(f"Average Recall@{top_k}:", round(average_recall, 4))
    print(
        "Average Latency:",
        round(average_latency * 1000, 3),
        "ms"
    )

    results_data = {
        "method": "BM25",
        "total_queries": len(benchmark),
        "hit_rate_at_3": hit_rate,
        "average_recall_at_3": average_recall,
        "average_latency_ms": average_latency * 1000
    }

    output_path = Path("data/processed/bm25_evaluation.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results_data, file, indent=4)

    print("\nEvaluation results saved to:", output_path)


if __name__ == "__main__":

    print("Loading documents...")

    chunks = load_chunks()

    print("Building BM25 index...")

    bm25 = build_bm25(chunks)

    benchmark = load_benchmark()

    evaluate(chunks, bm25, benchmark)
