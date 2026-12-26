
from keyword_search import load_chunks, build_bm25, search
import json

# Load all chunks
chunks = load_chunks()

# Create a lookup using chunk IDs
chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}

# Load benchmark
with open(
    "data/processed/benchmark.json",
    "r",
    encoding="utf-8"
) as file:
    benchmark = json.load(file)

# Build BM25
bm25 = build_bm25(chunks)

for item in benchmark:

    query = item["query"]

    print("\n" + "=" * 60)
    print("QUERY:", query)

    print("\nEXPECTED RELEVANT CHUNKS:")

    for chunk_id in item["relevant_chunk_ids"]:

        chunk = chunk_lookup.get(chunk_id)

        if chunk:
            print("\nChunk ID:", chunk_id)
            print("Filename:", chunk["filename"])
            print("Text:", chunk["text"][:250])

        else:
            print("\nChunk not found:", chunk_id)

    print("\nACTUAL TOP 3 SEARCH RESULTS:")

    results = search(query, chunks, bm25, top_k=3)

    for result in results:

        print("\nChunk ID:", result["chunk_id"])
        print("Filename:", result["filename"])
        print("BM25 Score:", round(result["score"], 4))
        print("Text:", result["text"][:250])

print("\nInspection completed!")
