from typing import TypedDict, List, Optional, Literal
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document
from pydantic import BaseModel, Field


class ValidationResult(BaseModel):
    is_relevant: bool = Field(
        description="Whether the answer is relevant to the question"
    )
    has_hallucination: bool = Field(
        description="Whether the answer contains hallucinations"
    )
    is_complete: bool = Field(
        description="Whether the answer is complete and high quality"
    )
    decision: Literal["approve", "regenerate", "retrieve"] = Field(
        description="Decision on next action"
    )
    feedback: str = Field(
        description="Feedback for improvement"
    )


class RAGState(TypedDict):
    question: str
    documents: List[Document]
    answer: str
    validation: Optional[ValidationResult]
    messages: List[BaseMessage]
    generation_count: int
    retrieval_count: int
    final_response: str
    error: Optional[str]
