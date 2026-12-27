import numpy as np
from pathlib import Path

from keyword_search import load_chunks
from generate_embeddings import load_model


def load_embeddings():

    file_path = Path("data/processed/embeddings.npy")

    embeddings = np.load(file_path)

    return embeddings


def search(query, chunks, embeddings, model, top_k=3):

    # Generate normalized query embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # Calculate cosine similarity
    scores = embeddings @ query_embedding

    # Get indices of top-scoring chunks
    top_indices = np.argsort(-scores)[:top_k]

    results = []

    for index in top_indices:

        results.append({
            "chunk_id": chunks[index]["chunk_id"],
            "filename": chunks[index]["filename"],
            "page_number": chunks[index]["page_number"],
            "score": float(scores[index]),
            "text": chunks[index]["text"]
        })

    return results


if __name__ == "__main__":

    print("Loading document chunks...")

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    print("\nLoading document embeddings...")

    embeddings = load_embeddings()

    print("Embedding shape:", embeddings.shape)

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Chunks and embeddings do not match!")

    print("\nLoading embedding model...")

    model = load_model()

    print("\nDense search engine ready!")

    while True:

        query = input("\nEnter your query (or 'exit'): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = search(
            query,
            chunks,
            embeddings,
            model,
            top_k=3
        )

        print("\n========== DENSE SEARCH RESULTS ==========")

        for rank, result in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print("Chunk ID:", result["chunk_id"])
            print("Filename:", result["filename"])
            print("Page:", result["page_number"])
            print("Score:", round(result["score"], 4))
            print("Text:", result["text"][:300])