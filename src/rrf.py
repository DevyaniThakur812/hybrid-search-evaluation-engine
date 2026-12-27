def reciprocal_rank_fusion(rankings, k=60, top_k=3):

    fused_scores = {}
    chunk_data = {}

    for ranking in rankings:

        for rank, result in enumerate(ranking, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0

            fused_scores[chunk_id] += 1 / (k + rank)

            chunk_data[chunk_id] = result

    sorted_chunks = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    results = []

    for chunk_id in sorted_chunks[:top_k]:

        result = chunk_data[chunk_id].copy()

        result["score"] = fused_scores[chunk_id]

        results.append(result)

    return results