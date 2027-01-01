import json
from pathlib import Path


questions = [
    # Direct keyword questions
    ("q001", "What is multiple inheritance in Python?",
     "keyword", "classes.txt"),

    ("q002", "What is a lambda expression in Python?",
     "keyword", "controlflow.txt"),

    ("q003", "What are list comprehensions?",
     "keyword", "datastructures.txt"),

    ("q004", "What is exception chaining?",
     "keyword", "errors.txt"),

    ("q005", "What are formatted string literals?",
     "keyword", "file_handling.txt"),

    ("q006", "What is the Python module search path?",
     "keyword", "modules.txt"),

    ("q007", "What is the purpose of the logging module?",
     "keyword", "standard_library_advanced.txt"),

    ("q008", "What is tab completion in the Python interpreter?",
     "keyword", "interactive.txt"),

    # Semantic questions
    ("q009", "How do I define a function in Python?",
     "semantic", "controlflow.txt"),

    ("q010", "How can I remove duplicate elements from a collection?",
     "semantic", "datastructures.txt"),

    ("q011", "How can I execute cleanup code even when an error occurs?",
     "semantic", "errors.txt"),

    ("q012", "How can I save structured Python data to a file and load it again?",
     "semantic", "file_handling.txt"),

    ("q013", "How can I make a class produce values one at a time instead of all at once?",
     "semantic", "classes.txt"),

    ("q014", "How can I find files whose names match a particular pattern?",
     "semantic", "standard_library.txt"),

    ("q015", "How can I perform accurate decimal calculations for financial applications?",
     "semantic", "standard_library_advanced.txt"),

    ("q016", "How can I make a Python file behave differently when executed directly rather than imported?",
     "semantic", "modules.txt"),

    # Technical questions
    ("q017", "What is the difference between class variables and instance variables?",
     "technical", "classes.txt"),

    ("q018", "What is the difference between positional-only and keyword-only parameters?",
     "technical", "controlflow.txt"),

    ("q019", "Why are lists inefficient when used as queues?",
     "technical", "datastructures.txt"),

    ("q020", "How does Python search for an exception handler when an exception occurs?",
     "technical", "errors.txt"),

    ("q021", "What is the difference between text mode and binary mode when opening files?",
     "technical", "file_handling.txt"),

    ("q022", "How does Python distinguish division from floor division?",
     "technical", "introduction.txt"),

    # Vague questions
    ("q023", "How do I repeat something a certain number of times?",
     "vague", "controlflow.txt"),

    ("q024", "How can I store information using names instead of numeric positions?",
     "vague", "datastructures.txt"),

    ("q025", "How do I measure how fast my Python code runs?",
     "vague", "standard_library.txt"),

    ("q026", "How can I run multiple tasks at the same time?",
     "vague", "standard_library_advanced.txt"),

    # Unanswerable questions
    ("q027", "What is the capital of France?",
     "unanswerable", None),

    ("q028", "Who won the 2026 FIFA World Cup?",
     "unanswerable", None),

    ("q029", "How do I configure a Kubernetes cluster?",
     "unanswerable", None),

    ("q030", "How do I train a convolutional neural network using PyTorch?",
     "unanswerable", None),
]


def build_benchmark():

    benchmark = []

    for query_id, query, category, filename in questions:

        answerable = category != "unanswerable"

        benchmark.append({
            "query_id": query_id,
            "query": query,
            "category": category,
            "expected_filename": filename,
            "answerable": answerable,
            "relevant_chunk_ids": [],
            "reference_answer": (
                "" if answerable
                else "Answer not found in the provided documents."
            ),
            "verified": False
        })

    return benchmark


if __name__ == "__main__":

    output_path = Path(
        "data/processed/benchmark_v2.json"
    )

    if output_path.exists():
        raise FileExistsError(
            "Benchmark already exists. "
            "Refusing to overwrite existing annotations."
        )

    benchmark = build_benchmark()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            benchmark,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("Benchmark draft created successfully!")
    print("Total questions:", len(benchmark))

    print(
        "Answerable:",
        sum(item["answerable"] for item in benchmark)
    )

    print(
        "Unanswerable:",
        sum(not item["answerable"] for item in benchmark)
    )

    print(
        "Verified questions:",
        sum(item["verified"] for item in benchmark)
    )

    print("Saved to:", output_path)