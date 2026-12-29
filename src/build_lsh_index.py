import numpy as np
from lsh_index import LSHIndex


if __name__ == "__main__":

    embeddings = np.load(
        "data/processed/embeddings.npy"
    )

    print("Embedding shape:", embeddings.shape)

    index = LSHIndex(
        dimensions=embeddings.shape[1],
        num_tables=10,
        num_planes=8,
        seed=42
    )

    index.build(embeddings)

    index.save()

    loaded_index = LSHIndex.load()

    loaded_index.validate_embeddings(embeddings)

    assert np.array_equal(
        index.hyperplanes,
        loaded_index.hyperplanes
    )

    assert index.tables == loaded_index.tables

    original = index.get_candidates(embeddings[0])

    restored = loaded_index.get_candidates(
        embeddings[0]
    )

    assert original == restored
    assert 0 in restored

    print("Total vectors:", len(embeddings))
    print("Candidate vectors:", len(restored))

    print(
        "Candidate reduction:",
        round(
            (1 - len(restored) / len(embeddings)) * 100,
            2
        ),
        "%"
    )

    print("LSH index saved successfully!")
    print("Persistence verification passed!")