
import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi


def tokenize(text):
    """
    Convert text into lowercase words.
    """
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())


def load_chunks():

    file_path = Path("data/processed/chunks.json")

    with open(file_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return chunks


def build_bm25(chunks):

    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    return bm25


def search(query, chunks, bm25, top_k=3):

    tokenized_query = tokenize(query)

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_k]:

        if scores[index] <= 0:
            continue

        results.append({
            "chunk_id": chunks[index]["chunk_id"],
            "filename": chunks[index]["filename"],
            "page_number": chunks[index]["page_number"],
            "score": float(scores[index]),
            "text": chunks[index]["text"]
        })

    return results


if __name__ == "__main__":

    print("Loading chunks...")

    chunks = load_chunks()

    print("Total chunks loaded:", len(chunks))

    print("\nBuilding BM25 search index...")

    bm25 = build_bm25(chunks)

    print("BM25 index created successfully!")

    query = input("\nEnter your search query: ")

    results = search(query, chunks, bm25)

    print("\nSearch Results:")

    if not results:
        print("No matching results found.")

    for result in results:

        print("\n-----------------------------")
        print("Chunk ID:", result["chunk_id"])
        print("Filename:", result["filename"])
        print("Page:", result["page_number"])
        print("BM25 Score:", round(result["score"], 4))
        print("Text:", result["text"][:300])

    print("\nSearch completed!")
