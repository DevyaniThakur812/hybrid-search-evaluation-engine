import json
from pathlib import Path
from collections import defaultdict


def export_documents():

    with open(
        "data/processed/chunks.json",
        encoding="utf-8"
    ) as f:
        chunks = json.load(f)

    grouped_chunks = defaultdict(list)

    for chunk in chunks:
        grouped_chunks[chunk["filename"]].append(chunk)

    output_dir = Path("data/annotation")
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename, document_chunks in sorted(
        grouped_chunks.items()
    ):

        output_path = output_dir / filename

        with open(output_path, "w", encoding="utf-8") as f:

            for chunk in document_chunks:

                f.write("\n" + "=" * 70 + "\n")
                f.write(
                    f"CHUNK ID: {chunk['chunk_id']}\n"
                )
                f.write("=" * 70 + "\n\n")
                f.write(chunk["text"])
                f.write("\n\n")

        print(
            f"Exported {filename}: "
            f"{len(document_chunks)} chunks"
        )

    print("\nAnnotation documents created successfully!")


if __name__ == "__main__":
    export_documents()