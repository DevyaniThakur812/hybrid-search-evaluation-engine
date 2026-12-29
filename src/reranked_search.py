from keyword_search import load_chunks, build_bm25
from dense_search import load_embeddings
from generate_embeddings import load_model

from hybrid_search import search as hybrid_search
from reranker import load_reranker, rerank


def search(
    query,
    chunks,
    bm25,
    embeddings,
    embedding_model,
    reranker_model,
    top_k=3,
    candidate_k=10,
    rerank_k=10,
    rrf_k=60,
    lsh_index=None,
    faiss_index=None
):

    hybrid_results = hybrid_search(
        query,
        chunks,
        bm25,
        embeddings,
        embedding_model,
        top_k=rerank_k,
        candidate_k=candidate_k,
        rrf_k=rrf_k,
        lsh_index=lsh_index,
        faiss_index=faiss_index
    )

    return rerank(
        query,
        hybrid_results,
        reranker_model,
        top_k=top_k
    )
    return final_results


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
    embedding_model = load_model()

    print("\nLoading cross-encoder model...")
    reranker_model = load_reranker()

    print("\nReranked search engine ready!")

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
            embedding_model,
            reranker_model,
            top_k=3
        )

        print(
            "\n========== RERANKED SEARCH RESULTS =========="
        )

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")

            print("Chunk ID:", result["chunk_id"])

            print("Filename:", result["filename"])

            print("Page:", result["page_number"])

            print(
                "RRF Score:",
                round(result["rrf_score"], 6)
            )

            print(
                "Cross-Encoder Score:",
                round(result["score"], 4)
            )

            print("Text:", result["text"][:300])