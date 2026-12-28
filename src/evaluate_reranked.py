import json
import time
from pathlib import Path

from keyword_search import load_chunks, build_bm25
from dense_search import load_embeddings
from generate_embeddings import load_model
from reranker import load_reranker
from reranked_search import search


def load_benchmark():

    file_path = Path("data/processed/benchmark.json")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_reranked():

    print("Loading documents...")
    chunks = load_chunks()

    print("Building BM25 index...")
    bm25 = build_bm25(chunks)

    print("Loading embeddings...")
    embeddings = load_embeddings()

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Chunks and embeddings do not match!")

    print("Loading embedding model...")
    embedding_model = load_model()

    print("Loading cross-encoder model...")
    reranker_model = load_reranker()

    benchmark = load_benchmark()

    top_k = 3
    candidate_k = 10
    rerank_k = 10
    rrf_k = 60

    total_recall = 0
    total_latency = 0
    hit_count = 0

    query_results = []

    for item in benchmark:

        query = item["query"]

        relevant_chunks = set(
            item["relevant_chunk_ids"]
        )

        start_time = time.perf_counter()

        results = search(
            query,
            chunks,
            bm25,
            embeddings,
            embedding_model,
            reranker_model,
            top_k=top_k,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            rrf_k=rrf_k
        )

        end_time = time.perf_counter()

        latency = (end_time - start_time) * 1000

        retrieved_chunks = [
            result["chunk_id"]
            for result in results
        ]

        relevant_retrieved = (
            set(retrieved_chunks) & relevant_chunks
        )

        recall = (
            len(relevant_retrieved) /
            len(relevant_chunks)
        )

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
        "method": "Hybrid Search + Cross-Encoder Reranking",
        "total_queries": total_queries,
        "candidate_k": candidate_k,
        "rerank_k": rerank_k,
        "rrf_k": rrf_k,
        "hit_rate_at_3": hit_count / total_queries,
        "average_recall_at_3": total_recall / total_queries,
        "average_latency_ms": total_latency / total_queries,
        "query_results": query_results
    }

    print("\n========== EVALUATION SUMMARY ==========")

    print("Total queries:", total_queries)

    print(
        "Hit Rate@3:",
        round(summary["hit_rate_at_3"], 4)
    )

    print(
        "Average Recall@3:",
        round(summary["average_recall_at_3"], 4)
    )

    print(
        "Average Latency (ms):",
        round(summary["average_latency_ms"], 4)
    )

    output_path = Path(
        "data/processed/reranked_evaluation.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nEvaluation saved to:", output_path)


if __name__ == "__main__":

    evaluate_reranked()