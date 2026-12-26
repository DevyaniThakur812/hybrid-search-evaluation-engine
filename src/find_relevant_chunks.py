
import json
import re

with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

topics = {
    "Python Functions": {
        "filename": "controlflow.txt",
        "keywords": [
            "def", "function", "arguments",
            "parameters", "return", "lambda"
        ]
    },
    "Python File Handling": {
        "filename": "file_handling.txt",
        "keywords": [
            "open(", "read(", "write(",
            "close(", "file object",
            "with statement", "with open"
        ]
    }
}

for topic, details in topics.items():
    print("\n" + "=" * 60)
    print("TOPIC:", topic)
    print("=" * 60)

    results = []

    for chunk in chunks:
        if details["filename"] not in chunk["filename"]:
            continue

        text = chunk["text"].lower()

        score = sum(
            len(re.findall(re.escape(keyword.lower()), text))
            for keyword in details["keywords"]
        )

        if score > 0:
            results.append((score, chunk))

    results.sort(key=lambda x: x[0], reverse=True)

    for score, chunk in results[:12]:
        print("\nChunk ID:", chunk["chunk_id"])
        print("Filename:", chunk["filename"])
        print("Keyword matches:", score)
        print("Text:", chunk["text"][:500])
