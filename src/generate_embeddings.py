import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

from keyword_search import load_chunks


def load_model():

    model = SentenceTransformer("all-MiniLM-L6-v2")

    return model


def generate_embeddings(chunks, model):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return embeddings


def save_embeddings(embeddings):

    output_path = Path("data/processed/embeddings.npy")

    np.save(output_path, embeddings)

    print("\nEmbeddings saved to:", output_path)


if __name__ == "__main__":

    print("Loading document chunks...")

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    print("\nLoading embedding model...")

    model = load_model()

    print("\nGenerating document embeddings...")

    embeddings = generate_embeddings(chunks, model)

    print("\nEmbedding shape:", embeddings.shape)

    print("Embedding dimensions:", embeddings.shape[1])

    save_embeddings(embeddings)

    print("\nEmbedding generation completed!")