from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "Python supports inheritance.",
    "Child classes inherit properties from parent classes.",
    "Python can read and write files."
]

print("\nGenerating embeddings...")

embeddings = model.encode(sentences)

print("\nEmbedding shape:", embeddings.shape)

# Calculate cosine similarity
similarity_matrix = cosine_similarity(embeddings)

print("\nCosine Similarity Matrix:")
print(similarity_matrix)

print("\nSentence Comparisons:")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):

        print("\nSentence 1:", sentences[i])
        print("Sentence 2:", sentences[j])

        print(
            "Similarity:",
            round(float(similarity_matrix[i][j]), 4)
        )