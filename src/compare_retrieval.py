import json
from pathlib import Path


EVALUATION_FILES = {
    "BM25": "bm25_evaluation.json",
    "Dense": "dense_evaluation.json",
    "Hybrid": "hybrid_evaluation.json",
    "Hybrid + Reranking": "reranked_evaluation.json"
}


def load_evaluation(filename):

    file_path = Path("data/processed") / filename

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def compare_retrieval():

    comparison = []

    for method, filename in EVALUATION_FILES.items():

        evaluation = load_evaluation(filename)

        comparison.append({
            "method": method,
            "total_queries": evaluation["total_queries"],
            "hit_rate_at_3": evaluation["hit_rate_at_3"],
            "average_recall_at_3": evaluation["average_recall_at_3"],
            "average_latency_ms": evaluation["average_latency_ms"]
        })

    query_counts = {
        result["total_queries"]
        for result in comparison
    }

    if len(query_counts) != 1:
        raise ValueError(
            "Evaluation files contain different query counts!"
        )

    print("\n========== RETRIEVAL COMPARISON ==========\n")

    print(
        f"{'Method':<24}"
        f"{'Hit Rate@3':>14}"
        f"{'Recall@3':>14}"
        f"{'Latency (ms)':>16}"
    )

    print("-" * 68)

    for result in comparison:

        print(
            f"{result['method']:<24}"
            f"{result['hit_rate_at_3']:>14.2%}"
            f"{result['average_recall_at_3']:>14.2%}"
            f"{result['average_latency_ms']:>16.4f}"
        )

    best_recall = max(
        result["average_recall_at_3"]
        for result in comparison
    )

    best_hit_rate = max(
        result["hit_rate_at_3"]
        for result in comparison
    )

    fastest_latency = min(
        result["average_latency_ms"]
        for result in comparison
    )

    best_recall_methods = [
        result["method"]
        for result in comparison
        if result["average_recall_at_3"] == best_recall
    ]

    best_hit_methods = [
        result["method"]
        for result in comparison
        if result["hit_rate_at_3"] == best_hit_rate
    ]

    fastest_methods = [
        result["method"]
        for result in comparison
        if result["average_latency_ms"] == fastest_latency
    ]

    print("\n========== KEY FINDINGS ==========")

    print("Highest Recall:", ", ".join(best_recall_methods))
    print("Highest Hit Rate:", ", ".join(best_hit_methods))
    print("Lowest Latency:", ", ".join(fastest_methods))

    summary = {
        "total_queries": comparison[0]["total_queries"],
        "results": comparison,
        "best_recall_methods": best_recall_methods,
        "best_hit_rate_methods": best_hit_methods,
        "fastest_methods": fastest_methods
    }

    output_path = Path(
        "data/processed/retrieval_comparison.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nComparison saved to:", output_path)


if __name__ == "__main__":

    compare_retrieval()