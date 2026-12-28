from keyword_search import load_chunks, build_bm25
from keyword_search import search as bm25_search

from dense_search import load_embeddings
from dense_search import search as dense_search

from generate_embeddings import load_model
from rrf import reciprocal_rank_fusion


def search(
    query,
    chunks,
    bm25,
    embeddings,
    model,
    top_k=3,
    candidate_k=10,
    rrf_k=60
):

    # Retrieve BM25 candidates
    bm25_results = bm25_search(
        query,
        chunks,
        bm25,
        top_k=candidate_k
    )

    # Retrieve dense search candidates
    dense_results = dense_search(
        query,
        chunks,
        embeddings,
        model,
        top_k=candidate_k
    )

    # Combine both rankings using RRF
    hybrid_results = reciprocal_rank_fusion(
        [bm25_results, dense_results],
        k=rrf_k,
        top_k=top_k
    )

    return hybrid_results


if __name__ == "__main__":

    print("Loading document chunks...")
    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    print("\nBuilding BM25 index...")
    bm25 = build_bm25(chunks)

    print("\nLoading document embeddings...")
    embeddings = load_embeddings()

    print("Embedding shape:", embeddings.shape)

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Chunks and embeddings do not match!")

    print("\nLoading embedding model...")
    model = load_model()

    print("\nHybrid search engine ready!")

    while True:

        query = input(
            "\nEnter your query (or 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = search(
            query,
            chunks,
            bm25,
            embeddings,
            model,
            top_k=3,
            candidate_k=10
        )

        print("\n========== HYBRID SEARCH RESULTS ==========")

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print("Chunk ID:", result["chunk_id"])
            print("Filename:", result["filename"])
            print("Page:", result["page_number"])
            print("RRF Score:", round(result["score"], 6))
            print("Text:", result["text"][:300])