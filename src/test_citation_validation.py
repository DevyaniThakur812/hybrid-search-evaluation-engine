from schemas import GeneratedAnswer
from answer_generator import validate_citations


results = [
    {
        "chunk_id": "test_chunk_0001",
        "filename": "test.txt",
        "page_number": None,
        "score": 0.95,
        "text": "Python functions are defined using def."
    }
]


# Test 1: Valid citation

valid_answer = GeneratedAnswer(
    answer="Python functions are defined using def.",
    answer_found=True,
    cited_chunk_ids=["test_chunk_0001"],
    confidence=0.9
)

citations = validate_citations(valid_answer, results)

assert len(citations) == 1
assert citations[0].chunk_id == "test_chunk_0001"
assert citations[0].filename == "test.txt"

print("PASS: Valid citation accepted")


# Test 2: Fabricated citation

invalid_answer = GeneratedAnswer(
    answer="Python functions are defined using def.",
    answer_found=True,
    cited_chunk_ids=["fake_chunk_9999"],
    confidence=0.9
)

try:
    validate_citations(invalid_answer, results)

except ValueError:
    print("PASS: Fabricated citation rejected")

else:
    raise AssertionError("Fabricated citation was accepted")


# Test 3: Insufficient context

unsupported_answer = GeneratedAnswer(
    answer="Answer not found in the provided documents.",
    answer_found=False,
    cited_chunk_ids=[],
    confidence=1.0
)

assert validate_citations(unsupported_answer, results) == []

print("PASS: Unsupported answer handled correctly")

print("\nAll citation validation tests passed!")