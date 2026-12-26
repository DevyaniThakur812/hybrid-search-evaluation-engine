import numpy as np
from pathlib import Path

from keyword_search import load_chunks


def verify_embeddings():

    chunks = load_chunks()

    file_path = Path("data/processed/embeddings.npy")

    embeddings = np.load(file_path)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)

    # Check vector magnitudes
    norms = np.linalg.norm(embeddings, axis=1)

    print("\nMinimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())

    print("\nFirst chunk ID:", chunks[0]["chunk_id"])

    print(
        "First 10 embedding values:",
        embeddings[0][:10]
    )

    # Validation checks
    assert embeddings.shape == (len(chunks), 384), \
        "Incorrect embedding shape!"

    assert np.isfinite(embeddings).all(), \
        "Invalid embedding values!"

    assert np.allclose(norms, 1.0, atol=1e-5), \
        "Embeddings are not normalized!"

    print("\nAll embedding verification checks passed!")


if __name__ == "__main__":

    verify_embeddings()