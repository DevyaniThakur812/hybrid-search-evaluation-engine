import time

from keyword_search import load_chunks, build_bm25
from dense_search import load_embeddings
from generate_embeddings import load_model
from faiss_search import load_index
from reranker import load_reranker
from reranked_search import search

from answer_generator import load_llm, generate_answer
from schemas import RAGResponse


class RAGPipeline:

    def __init__(self):
        print("Loading document chunks...")
        self.chunks = load_chunks()

        print("Building BM25 index...")
        self.bm25 = build_bm25(self.chunks)

        print("Loading embeddings...")
        self.embeddings = load_embeddings()

        if len(self.chunks) != len(self.embeddings):
            raise ValueError("Chunk and embedding count mismatch")

        print("Loading FAISS Flat index...")
        self.faiss_index = load_index(
            self.embeddings,
            "flat"
        )

        print("Loading embedding model...")
        self.embedding_model = load_model()

        print("Loading reranker...")
        self.reranker_model = load_reranker()

        print("Initializing LLM...")
        self.client, self.model_name = load_llm()

        print("\nRAG pipeline ready!")


    def answer(self, question, top_k=3):

        if not question.strip():
            raise ValueError("Question cannot be empty")

        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()

        results = search(
            question,
            self.chunks,
            self.bm25,
            self.embeddings,
            self.embedding_model,
            self.reranker_model,
            top_k=top_k,
            candidate_k=10,
            rerank_k=10,
            faiss_index=self.faiss_index
        )

        retrieval_latency = (
            time.perf_counter() - retrieval_start
        ) * 1000

        generated, citations, generation_latency = (
            generate_answer(
                question,
                results,
                self.client,
                self.model_name
            )
        )

        total_latency = (
            time.perf_counter() - total_start
        ) * 1000

        return RAGResponse(
            question=question,
            answer=generated.answer,
            answer_found=generated.answer_found,
            citations=citations,
            confidence=generated.confidence,
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=generation_latency,
            total_latency_ms=total_latency,
            model=self.model_name
        )


if __name__ == "__main__":

    pipeline = RAGPipeline()

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        try:
            response = pipeline.answer(question)

            print("\n========== RAG RESPONSE ==========")

            print(response.model_dump_json(indent=4))

        except Exception as error:
            print(f"\nRAG request failed: {error}")