from pydantic import BaseModel, Field, ConfigDict, model_validator


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    filename: str
    page_number: int | None = None
    retrieval_score: float


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    answer_found: bool
    cited_chunk_ids: list[str]
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_answer(self):
        if self.answer_found and not self.cited_chunk_ids:
            raise ValueError("An answer must include citations")

        if not self.answer_found and self.cited_chunk_ids:
            raise ValueError("Unsupported answers cannot have citations")

        return self


class RAGResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    answer_found: bool
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    model: str