
import json
from pathlib import Path
from document_loader import load_documents

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def create_chunks(documents):

    all_chunks = []

    for doc in documents:

        text = doc["text"]
        filename = doc["filename"]
        page_number = doc["page_number"]

        start = 0
        chunk_number = 1

        while start < len(text):

            end = start + CHUNK_SIZE

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunk = {
                    "chunk_id": f"{Path(filename).stem}_chunk_{chunk_number:04d}",
                    "filename": filename,
                    "page_number": page_number,
                    "text": chunk_text
                }

                all_chunks.append(chunk)

            chunk_number += 1

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return all_chunks


if __name__ == "__main__":

    documents = load_documents("data/raw")

    chunks = create_chunks(documents)

    print("\nTotal documents loaded:", len(documents))
    print("Total chunks created:", len(chunks))

    print("\nFirst 3 chunks:")

    for chunk in chunks[:3]:

        print("\nChunk ID:", chunk["chunk_id"])
        print("Filename:", chunk["filename"])
        print("Page:", chunk["page_number"])
        print("Text:", chunk["text"][:150])

    output_folder = Path("data/processed")
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\nChunks saved successfully!")
    print("Output file:", output_file)
