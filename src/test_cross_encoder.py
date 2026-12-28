from sentence_transformers import CrossEncoder


print("Loading cross-encoder model...")

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

query = "How do I define a function in Python?"

documents = [
    "Python functions are defined using the def keyword.",

    "Python supports inheritance and object-oriented programming.",

    "The Python standard library contains many modules.",

    "A function can accept parameters and return a value."
]

pairs = [
    [query, document]
    for document in documents
]

print("\nCalculating relevance scores...")

scores = model.predict(pairs)

print("\n========== ORIGINAL RESULTS ==========")

for document, score in zip(documents, scores):

    print("\nDocument:", document)
    print("Score:", round(float(score), 4))


ranked_results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

print("\n========== RERANKED RESULTS ==========")

for rank, (document, score) in enumerate(
    ranked_results,
    start=1
):

    print("\nRank:", rank)
    print("Document:", document)
    print("Score:", round(float(score), 4))