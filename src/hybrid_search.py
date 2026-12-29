from keyword_search import load_chunks, build_bm25
from keyword_search import search as bm25_search
from indexed_search import search as indexed_search
from rrf import reciprocal_rank_fusion
from faiss_search import search as faiss_search


def search(
    query,
    chunks,
    bm25,
    embeddings,
    model,
    top_k=3,
    candidate_k=10,
    rrf_k=60,
    lsh_index=None,
    faiss_index=None
):

    bm25_results = bm25_search(
        query,
        chunks,
        bm25,
        top_k=candidate_k
    )

    if faiss_index is not None and lsh_index is not None:
        raise ValueError("Select only one vector index")

    if faiss_index is not None:

        dense_results = faiss_search(
            query,
            chunks,
            faiss_index,
            model,
            top_k=candidate_k
        )

    elif lsh_index is not None:

        dense_results = indexed_search(
            query,
            chunks,
            embeddings,
            model,
            lsh_index,
            top_k=candidate_k
        )

    else:

        from dense_search import search as dense_search

        dense_results = dense_search(
            query,
            chunks,
            embeddings,
            model,
            top_k=candidate_k
        )

    return reciprocal_rank_fusion(
        [bm25_results, dense_results],
        k=rrf_k,
        top_k=top_k
    )

if __name__ == "__main__":

    import numpy as np
    from generate_embeddings import load_model
    from lsh_index import LSHIndex

    chunks = load_chunks()
    bm25 = build_bm25(chunks)

    embeddings = np.load(
        "data/processed/embeddings.npy"
    )

    index = LSHIndex.load()
    index.validate_embeddings(embeddings)

    model = load_model()

    while True:

        query = input("\nEnter query (or exit): ")

        if query.lower() == "exit":
            break

        results = search(
            query,
            chunks,
            bm25,
            embeddings,
            model,
            lsh_index=index
        )

        for rank, result in enumerate(
            results, start=1
        ):

            print("\nRank:", rank)
            print("Chunk ID:", result["chunk_id"])
            print("Score:", result["score"])
            print("Text:", result["text"][:300])