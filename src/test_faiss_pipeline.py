from keyword_search import load_chunks, build_bm25
from dense_search import load_embeddings
from generate_embeddings import load_model
from reranker import load_reranker
from reranked_search import search
from faiss_search import load_index


chunks = load_chunks()
bm25 = build_bm25(chunks)

embeddings = load_embeddings()

assert len(chunks) == len(embeddings)

index = load_index(embeddings, "hnsw")

embedding_model = load_model()
reranker_model = load_reranker()

query = "How does exception handling work in Python?"

results = search(
    query,
    chunks,
    bm25,
    embeddings,
    embedding_model,
    reranker_model,
    faiss_index=index
)

assert len(results) == 3

print("\nQuery:", query)

for rank, result in enumerate(results, start=1):

    print("\nRank:", rank)
    print("Chunk ID:", result["chunk_id"])
    print("RRF score:", result["rrf_score"])
    print("Reranker score:", result["score"])
    print("Text:", result["text"][:300])

print("\nFAISS hybrid pipeline test passed!")