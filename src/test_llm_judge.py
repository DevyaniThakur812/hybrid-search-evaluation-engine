from rag_pipeline import RAGPipeline
from llm_judge import judge_answer

import json


pipeline = RAGPipeline()

question = "What is multiple inheritance in Python?"

reference_answer = (
    "Multiple inheritance allows a class "
    "to inherit from multiple base classes."
)

response, results = pipeline.answer_with_context(
    question,
    method="Dense"
)

context = [
    {
        "chunk_id": result["chunk_id"],
        "text": result["text"]
    }
    for result in results
]

print("\n========== GENERATED ANSWER ==========")
print(response.answer)

if response.answer_found:

    evaluation = judge_answer(
        question,
        reference_answer,
        response.answer,
        context,
        pipeline.client,
        pipeline.model_name
    )

    print("\n========== JUDGE EVALUATION ==========")

    print(json.dumps(evaluation, indent=4))

else:

    print("The pipeline abstained from answering.")