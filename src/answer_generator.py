import os
import time

from dotenv import load_dotenv
from google import genai

from schemas import GeneratedAnswer, Citation
from prompt_builder import build_prompt


load_dotenv()


def load_llm():
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing")

    if not model_name:
        raise ValueError("GEMINI_MODEL is missing")

    client = genai.Client(api_key=api_key)

    return client, model_name


def validate_citations(generated_answer, results):
    available_chunks = {
        result["chunk_id"]: result
        for result in results
    }

    citations = []

    for chunk_id in dict.fromkeys(
        generated_answer.cited_chunk_ids
    ):
        if chunk_id not in available_chunks:
            raise ValueError(
                f"Invalid citation: {chunk_id}"
            )

        chunk = available_chunks[chunk_id]

        citations.append(
            Citation(
                chunk_id=chunk["chunk_id"],
                filename=chunk["filename"],
                page_number=chunk["page_number"],
                retrieval_score=chunk["score"]
            )
        )

    return citations


def generate_answer(question, results, client, model_name):
    if not results:
        return GeneratedAnswer(
            answer="Answer not found in the provided documents.",
            answer_found=False,
            cited_chunk_ids=[],
            confidence=0.0
        ), [], 0.0

    prompt = build_prompt(question, results)

    start = time.perf_counter()

    response = client.interactions.create(
        model=model_name,
        input=prompt,
        store=False,
        timeout=60
    )

    generation_latency = (
        time.perf_counter() - start
    ) * 1000

    raw_answer = response.output_text

    if not raw_answer:
        raise ValueError("LLM returned an empty response")

    raw_answer = raw_answer.strip()

    if raw_answer.startswith("```"):
        lines = raw_answer.splitlines()

        if lines[-1].strip() == "```":
            raw_answer = "\n".join(lines[1:-1])

    generated_answer = GeneratedAnswer.model_validate_json(
        raw_answer
    )

    citations = validate_citations(
        generated_answer,
        results
    )

    return generated_answer, citations, generation_latency