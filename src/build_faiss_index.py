import faiss
import numpy as np
from pathlib import Path
from lsh_index import embedding_fingerprint


if __name__ == "__main__":

    embeddings = np.load(
        "data/processed/embeddings.npy"
    )

    embeddings = np.ascontiguousarray(
        embeddings, dtype=np.float32
    )

    dimensions = embeddings.shape[1]

    output_dir = Path("data/processed/faiss_index")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Exact vector index
    flat_index = faiss.IndexFlatIP(dimensions)

    flat_index.add(embeddings)

    # Approximate HNSW vector index
    hnsw_index = faiss.IndexHNSWFlat(
        dimensions,
        32,
        faiss.METRIC_INNER_PRODUCT
    )

    hnsw_index.hnsw.efConstruction = 100
    hnsw_index.hnsw.efSearch = 64

    hnsw_index.add(embeddings)

    # Save both indexes
    faiss.write_index(
        flat_index,
        str(output_dir / "flat.index")
    )

    faiss.write_index(
        hnsw_index,
        str(output_dir / "hnsw.index")
    )

    (output_dir / "fingerprint.txt").write_text(
        embedding_fingerprint(embeddings)
    )

    # Verify saved indexes
    for name in ["flat", "hnsw"]:

        restored = faiss.read_index(
            str(output_dir / f"{name}.index")
        )

        assert restored.ntotal == len(embeddings)
        assert restored.d == dimensions

        print(name, "vectors:", restored.ntotal)

    print("Embedding dimensions:", dimensions)
    print("FAISS indexes saved successfully!")