
from pathlib import Path
from pypdf import PdfReader

print("Document loader started!")


def load_documents(folder_path):

    documents = []
    folder = Path(folder_path)

    print("Looking for documents in:", folder.resolve())

    if not folder.exists():
        print("ERROR: Data folder does not exist!")
        return documents

    for file_path in folder.iterdir():

        if file_path.suffix.lower() in [".txt", ".md"]:

            text = file_path.read_text(encoding="utf-8")

            documents.append({
                "filename": file_path.name,
                "page_number": None,
                "text": text
            })

        elif file_path.suffix.lower() == ".pdf":

            reader = PdfReader(file_path)

            for page_number, page in enumerate(reader.pages, start=1):

                text = page.extract_text() or ""

                documents.append({
                    "filename": file_path.name,
                    "page_number": page_number,
                    "text": text
                })

    return documents


if __name__ == "__main__":

    print("Starting document loading...")

    docs = load_documents("data/raw")

    print("\nTotal documents/pages loaded:", len(docs))

    for doc in docs:

        print("\nFilename:", doc["filename"])
        print("Page:", doc["page_number"])
        print("Text preview:", doc["text"][:200])

    print("\nDocument loading completed!")
