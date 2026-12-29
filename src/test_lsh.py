import numpy as np


vectors = np.array([
    [1.0, 0.1],
    [0.9, 0.2],
    [-1.0, 0.1],
    [-0.9, 0.2],
    [0.1, -1.0]
])


hyperplanes = np.array([
    [1.0, 0.0],
    [0.0, 1.0]
])


def generate_hash(vector, hyperplanes):

    projections = hyperplanes @ vector

    bits = (projections >= 0).astype(int)

    hash_value = "".join(map(str, bits))

    return hash_value


buckets = {}


for index, vector in enumerate(vectors):

    hash_value = generate_hash(vector, hyperplanes)

    if hash_value not in buckets:
        buckets[hash_value] = []

    buckets[hash_value].append(index)

    print("Vector:", vector)
    print("Hash:", hash_value)
    print()


print("========== HASH BUCKETS ==========")

for hash_value, indices in buckets.items():
    print(hash_value, ":", indices)


query = np.array([1.0, 0.15])

query_hash = generate_hash(query, hyperplanes)

candidates = buckets.get(query_hash, [])


print("\n========== QUERY RESULTS ==========")

print("Query vector:", query)
print("Query hash:", query_hash)
print("Candidate indices:", candidates)

print("Total vectors:", len(vectors))
print("Candidate vectors:", len(candidates))