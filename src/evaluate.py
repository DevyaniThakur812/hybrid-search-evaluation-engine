import json
import time
import statistics
import inspect
from pathlib import Path

import numpy as np

from keyword_search import load_chunks, build_bm25
from keyword_search import search as bm25_search

from dense_search import load_embeddings
from generate_embeddings import load_model

from faiss_search import load_index
from faiss_search import search as faiss_search

from hybrid_search import search as hybrid_search

from reranker import load_reranker
from reranked_search import search as reranked_search


TOP_K = 10


def load_benchmark():

    path = Path("data/processed/benchmark_v2.json")

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def calculate_metrics(retrieved_ids, relevant_ids):

    relevant_ids = set(relevant_ids)

    top_3 = set(retrieved_ids[:3])
    top_10 = set(retrieved_ids[:10])

    hit_at_3 = int(bool(top_3 & relevant_ids))

    recall_at_3 = len(top_3 & relevant_ids) / len(relevant_ids)

    recall_at_10 = len(top_10 & relevant_ids) / len(relevant_ids)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_ids[:10], start=1):

        if chunk_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    return {
        "hit_at_3": hit_at_3,
        "recall_at_3": recall_at_3,
        "recall_at_10": recall_at_10,
        "reciprocal_rank": reciprocal_rank
    }


def evaluate():

    print("Loading documents...")
    chunks = load_chunks()

    print("Building BM25 index...")
    bm25 = build_bm25(chunks)

    print("Loading embeddings...")
    embeddings = load_embeddings()

    print("Loading FAISS Flat index...")
    index = load_index(embeddings, "flat")

    print("Loading embedding model...")
    embedding_model = load_model()

    print("Loading reranker...")
    reranker_model = load_reranker()

    benchmark = load_benchmark()

    questions = [
        item for item in benchmark
        if item["answerable"] and item["verified"]
    ]

    print("Answerable questions:", len(questions))
    print("Excluded questions:", len(benchmark) - len(questions))

    # Adapt to the existing FAISS function parameter names.
    def dense(query):

        arguments = {
            "query": query,
            "chunks": chunks,
            "embeddings": embeddings,
            "index": index,
            "faiss_index": index,
            "model": embedding_model,
            "embedding_model": embedding_model,
            "top_k": TOP_K
        }

        parameters = inspect.signature(faiss_search).parameters

        return faiss_search(**{
            name: arguments[name]
            for name in parameters
            if name in arguments
        })

    methods = {

        "BM25": lambda query: bm25_search(
            query,
            chunks,
            bm25,
            top_k=TOP_K
        ),

        "Dense": dense,

        "Hybrid": lambda query: hybrid_search(
            query,
            chunks,
            bm25,
            embeddings,
            embedding_model,
            top_k=TOP_K,
            candidate_k=10,
            faiss_index=index
        ),

        "Hybrid + Reranking": lambda query: reranked_search(
            query,
            chunks,
            bm25,
            embeddings,
            embedding_model,
            reranker_model,
            top_k=TOP_K,
            candidate_k=10,
            rerank_k=10,
            faiss_index=index
        )
    }

    print("\nWarming up search engines...")

    for name, search_function in methods.items():
        search_function("How do I create a Python list?")
        print(name, "ready")

    all_results = {
        name: [] for name in methods
    }

    print("\n========== RUNNING BENCHMARK ==========")

    for number, item in enumerate(questions, start=1):

        query = item["query"]
        relevant_ids = item["relevant_chunk_ids"]

        print(f"\n[{number}/{len(questions)}] {query}")

        for method_name, search_function in methods.items():

            start = time.perf_counter()

            results = search_function(query)

            latency = (time.perf_counter() - start) * 1000

            retrieved_ids = [
                result["chunk_id"]
                for result in results
            ]

            metrics = calculate_metrics(
                retrieved_ids,
                relevant_ids
            )

            record = {
                "query_id": item["query_id"],
                "query": query,
                "category": item["category"],
                "relevant_chunk_ids": relevant_ids,
                "retrieved_chunk_ids": retrieved_ids,
                "latency_ms": latency,
                **metrics
            }

            all_results[method_name].append(record)

            print(
                f"{method_name:<22} "
                f"Recall@3: {metrics['recall_at_3']:.3f} "
                f"Latency: {latency:.2f} ms"
            )

    summary = []

    for method_name, records in all_results.items():

        latencies = [
            record["latency_ms"]
            for record in records
        ]

        summary.append({
            "method": method_name,
            "hit_rate_at_3": statistics.mean(
                r["hit_at_3"] for r in records
            ),
            "recall_at_3": statistics.mean(
                r["recall_at_3"] for r in records
            ),
            "recall_at_10": statistics.mean(
                r["recall_at_10"] for r in records
            ),
            "mrr_at_10": statistics.mean(
                r["reciprocal_rank"] for r in records
            ),
            "average_latency_ms": statistics.mean(latencies),
            "p95_latency_ms": float(
                np.percentile(latencies, 95)
            )
        })

    print("\n========== RETRIEVAL COMPARISON ==========")

    print(
        f"{'Method':<22}"
        f"{'Hit@3':>10}"
        f"{'Recall@3':>12}"
        f"{'Recall@10':>12}"
        f"{'MRR@10':>10}"
        f"{'Avg (ms)':>12}"
        f"{'P95 (ms)':>12}"
    )

    print("-" * 90)

    for result in summary:

        print(
            f"{result['method']:<22}"
            f"{result['hit_rate_at_3']:>10.2%}"
            f"{result['recall_at_3']:>12.2%}"
            f"{result['recall_at_10']:>12.2%}"
            f"{result['mrr_at_10']:>10.4f}"
            f"{result['average_latency_ms']:>12.2f}"
            f"{result['p95_latency_ms']:>12.2f}"
        )

    output = {
        "total_benchmark_questions": len(benchmark),
        "evaluated_questions": len(questions),
        "excluded_questions": len(benchmark) - len(questions),
        "top_k": TOP_K,
        "vector_index": "FAISS Flat",
        "candidate_k": 10,
        "rerank_k": 10,
        "summary": summary,
        "per_query_results": all_results
    }

    output_path = Path(
        "data/processed/unified_evaluation.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nEvaluation saved to:", output_path)


if __name__ == "__main__":
    evaluate()