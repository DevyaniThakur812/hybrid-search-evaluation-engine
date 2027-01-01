import argparse
import json
import hashlib
import statistics
from pathlib import Path

from rag_pipeline import RAGPipeline
from llm_judge import judge_answer


BENCHMARK_PATH = Path(
    "data/processed/benchmark_v2.json"
)

OUTPUT_PATH = Path(
    "data/processed/rag_evaluation.json"
)

METHODS = [
    "BM25",
    "Dense",
    "Hybrid + Reranking"
]


def mean_or_none(values):

    values = [
        value for value in values
        if value is not None
    ]

    return statistics.mean(values) if values else None


def validate_citations(response, context):

    if not response["answer_found"]:
        return None

    allowed = {
        (chunk["chunk_id"], chunk["filename"])
        for chunk in context
    }

    citations = response["citations"]

    return bool(citations) and all(
        (citation["chunk_id"], citation["filename"])
        in allowed
        for citation in citations
    )


def summarize(records):

    summary = []

    for method in METHODS:

        rows = [
            record for record in records.values()
            if record["method"] == method
            and "judge" in record
        ]

        answerable = [
            row for row in rows
            if row["answerable"]
        ]

        unanswerable = [
            row for row in rows
            if not row["answerable"]
        ]

        answered = [
            row for row in rows
            if row["response"]["answer_found"]
        ]

        scored = [
            row for row in answered
            if row["judge"]["faithfulness"] is not None
        ]

        summary.append({
            "method": method,
            "evaluated_questions": len(rows),

            "faithfulness": mean_or_none([
                row["judge"]["faithfulness"]
                for row in scored
            ]),

            "hallucination_ratio": mean_or_none([
                row["judge"]["hallucination_ratio"]
                for row in scored
            ]),

            "unsupported_response_rate": mean_or_none([
                row["judge"]["hallucination_ratio"] > 0
                for row in scored
            ]),

            "answer_correctness": mean_or_none([
                row["judge"]["correctness"]
                for row in answerable
            ]),

            "citation_validity": mean_or_none([
                row["citation_valid"]
                for row in answered
            ]),

            "abstention_accuracy": mean_or_none([
                not row["response"]["answer_found"]
                for row in unanswerable
            ]),

            "answerable_coverage": mean_or_none([
                row["response"]["answer_found"]
                for row in answerable
            ]),

            "average_latency_ms": mean_or_none([
                row["response"]["total_latency_ms"]
                for row in rows
            ]),

            "faithfulness_scored_count": len(scored)
        })

    return summary


def save_progress(data):

    data["summary"] = summarize(data["records"])

    data["completed_evaluations"] = sum(
        "judge" in record
        for record in data["records"].values()
    )

    data["complete"] = (
        data["completed_evaluations"]
        == data["expected_evaluations"]
    )

    temporary_path = OUTPUT_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(data, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    temporary_path.replace(OUTPUT_PATH)


def evaluate(smoke=False):

    benchmark = json.loads(
        BENCHMARK_PATH.read_text(encoding="utf-8")
    )

    if not all(item["verified"] for item in benchmark):
        raise ValueError("Benchmark contains unverified items")

    pipeline = RAGPipeline()

    settings = {
        "model": pipeline.model_name,
        "methods": METHODS,
        "top_k": 3,
        "candidate_k": 10,
        "rerank_k": 10,
        "benchmark_hash": hashlib.sha256(
            BENCHMARK_PATH.read_bytes()
        ).hexdigest()
    }

    if OUTPUT_PATH.exists():

        data = json.loads(
            OUTPUT_PATH.read_text(encoding="utf-8")
        )

        if data["settings"] != settings:
            raise ValueError(
                "Existing evaluation settings do not match"
            )

        print("Resuming previous evaluation...")

    else:

        data = {
            "settings": settings,
            "expected_evaluations": (
                len(benchmark) * len(METHODS)
            ),
            "records": {}
        }

    questions = benchmark

    if smoke:

        questions = [
            next(q for q in benchmark if q["answerable"]),
            next(q for q in benchmark if not q["answerable"])
        ]

    for item in questions:

        for method in METHODS:

            key = f"{item['query_id']}::{method}"

            if (
                key in data["records"]
                and "judge" in data["records"][key]
            ):
                print("Skipping completed:", key)
                continue

            print("\n" + "=" * 60)
            print("Method:", method)
            print("Question:", item["query"])

            # Generate only if no saved answer exists.
            if key not in data["records"]:

                response, retrieved = (
                    pipeline.answer_with_context(
                        item["query"],
                        method=method
                    )
                )

                response_data = response.model_dump(
                    mode="json"
                )

                context = [
                    {
                        "chunk_id": result["chunk_id"],
                        "filename": result["filename"],
                        "text": result["text"]
                    }
                    for result in retrieved
                ]

                data["records"][key] = {
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "method": method,
                    "answerable": item["answerable"],
                    "reference_answer": item["reference_answer"],
                    "response": response_data,
                    "retrieved_context": context,
                    "citation_valid": validate_citations(
                        response_data,
                        context
                    )
                }

                save_progress(data)

            record = data["records"][key]

            print("Answer:", record["response"]["answer"])

            # Refusals have no factual answer to judge.
            if not record["response"]["answer_found"]:

                record["judge"] = {
                    "total_claims": 0,
                    "supported_claims": 0,
                    "correctness": (
                        0 if item["answerable"] else 1
                    ),
                    "faithfulness": None,
                    "hallucination_ratio": None,
                    "reason": "System abstained from answering."
                }

            else:

                record["judge"] = judge_answer(
                    item["query"],
                    item["reference_answer"],
                    record["response"]["answer"],
                    record["retrieved_context"],
                    pipeline.client,
                    pipeline.model_name
                )

            save_progress(data)

            print("Faithfulness:", record["judge"]["faithfulness"])
            print("Correctness:", record["judge"]["correctness"])

            print(
                "Progress:",
                data["completed_evaluations"],
                "/",
                data["expected_evaluations"]
            )

    save_progress(data)

    print("\n========== RAG EVALUATION SUMMARY ==========")

    print(json.dumps(data["summary"], indent=4))

    print("\nResults saved to:", OUTPUT_PATH)
    print("Full benchmark complete:", data["complete"])


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    evaluate(smoke=args.smoke)