import json
import hashlib
import numpy as np
from pathlib import Path


def embedding_fingerprint(embeddings):
    return hashlib.sha256(
        embeddings.tobytes()
    ).hexdigest()


class LSHIndex:

    def __init__(
        self,
        dimensions=384,
        num_tables=10,
        num_planes=8,
        seed=42
    ):
        self.dimensions = dimensions
        self.num_tables = num_tables
        self.num_planes = num_planes

        rng = np.random.default_rng(seed)

        self.hyperplanes = rng.standard_normal(
            (num_tables, num_planes, dimensions)
        ).astype(np.float32)

        self.tables = [
            {} for _ in range(num_tables)
        ]

        self.fingerprint = None

    def generate_hash(self, vector, hyperplanes):

        projections = hyperplanes @ vector

        bits = (projections >= 0).astype(int)

        return "".join(map(str, bits))

    def build(self, embeddings):

        if embeddings.ndim != 2:
            raise ValueError("Expected a 2D matrix")

        if embeddings.shape[1] != self.dimensions:
            raise ValueError("Dimension mismatch")

        self.tables = [
            {} for _ in range(self.num_tables)
        ]

        for table_index in range(self.num_tables):

            hyperplanes = self.hyperplanes[table_index]
            table = self.tables[table_index]

            for vector_index, vector in enumerate(embeddings):

                hash_value = self.generate_hash(
                    vector, hyperplanes
                )

                table.setdefault(
                    hash_value, []
                ).append(vector_index)

        self.fingerprint = embedding_fingerprint(
            embeddings
        )

    def get_candidates(self, query_embedding):

        candidates = set()

        for table_index in range(self.num_tables):

            hash_value = self.generate_hash(
                query_embedding,
                self.hyperplanes[table_index]
            )

            bucket = self.tables[table_index].get(
                hash_value, []
            )

            candidates.update(bucket)

        return sorted(candidates)

    def save(self, directory="data/processed/lsh_index"):

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        np.save(
            directory / "hyperplanes.npy",
            self.hyperplanes
        )

        index_data = {
            "dimensions": self.dimensions,
            "num_tables": self.num_tables,
            "num_planes": self.num_planes,
            "fingerprint": self.fingerprint,
            "tables": self.tables
        }

        with open(
            directory / "index.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(index_data, file)

    @classmethod
    def load(
        cls,
        directory="data/processed/lsh_index"
    ):

        directory = Path(directory)

        with open(
            directory / "index.json",
            "r",
            encoding="utf-8"
        ) as file:

            index_data = json.load(file)

        index = cls(
            dimensions=index_data["dimensions"],
            num_tables=index_data["num_tables"],
            num_planes=index_data["num_planes"]
        )

        index.hyperplanes = np.load(
            directory / "hyperplanes.npy"
        )

        index.tables = index_data["tables"]

        index.fingerprint = index_data["fingerprint"]

        return index

    def validate_embeddings(self, embeddings):

        if self.fingerprint != embedding_fingerprint(
            embeddings
        ):
            raise ValueError(
                "Embeddings changed. Rebuild the LSH index."
            )