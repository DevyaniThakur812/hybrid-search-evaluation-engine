from sentence_transformers import CrossEncoder


def load_reranker():

    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    return model


def rerank(query, results, model, top_k=3):

    if not results:
        return []

    pairs = [
        [query, result["text"]]
        for result in results
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    reranked_results = []

    for result, score in zip(results, scores):

        new_result = result.copy()

        new_result["rrf_score"] = result["score"]

        new_result["score"] = float(score)

        reranked_results.append(new_result)

    reranked_results.sort(
        key=lambda result: result["score"],
        reverse=True
    )

    return reranked_results[:top_k]