
import json
from pathlib import Path

file_path = Path("data/processed/chunks.json")

with open(file_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks:", len(chunks))

# Check unique chunk IDs
chunk_ids = [chunk["chunk_id"] for chunk in chunks]

print(
    "All IDs unique:",
    len(chunk_ids) == len(set(chunk_ids))
)

# Check chunk sizes
invalid_sizes = [
    chunk for chunk in chunks
    if len(chunk["text"]) > 500
]

print("Chunks exceeding 500 characters:", len(invalid_sizes))

# Check empty chunks
empty_chunks = [
    chunk for chunk in chunks
    if not chunk["text"].strip()
]

print("Empty chunks:", len(empty_chunks))

# Check metadata
missing_metadata = [
    chunk for chunk in chunks
    if not chunk["chunk_id"]
    or not chunk["filename"]
    or "page_number" not in chunk
]

print("Chunks with missing metadata:", len(missing_metadata))

print("\nValidation completed!")
