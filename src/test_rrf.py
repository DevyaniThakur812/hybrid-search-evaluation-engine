from rrf import reciprocal_rank_fusion


bm25_results = [
    {"chunk_id": "A", "score": 10.8},
    {"chunk_id": "B", "score": 8.5},
    {"chunk_id": "C", "score": 7.2}
]

dense_results = [
    {"chunk_id": "C", "score": 0.92},
    {"chunk_id": "A", "score": 0.85},
    {"chunk_id": "D", "score": 0.76}
]

results = reciprocal_rank_fusion(
    [bm25_results, dense_results],
    k=60,
    top_k=4
)

print("========== RRF RESULTS ==========")

for rank, result in enumerate(results, start=1):

    print("Rank:", rank)
    print("Chunk ID:", result["chunk_id"])
    print("RRF Score:", round(result["score"], 6))
    print()

assert [r["chunk_id"] for r in results] == [
    "A", "C", "B", "D"
]

print("RRF test passed!")