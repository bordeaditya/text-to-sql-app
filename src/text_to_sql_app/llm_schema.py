from __future__ import annotations

import json
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from text_to_sql_app.intent_loader import is_supported_intent


SQLParam = Union[str, int, float, bool, None]


class MovieIntentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str = Field(description="One supported snake_case intent label for the user question.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Classifier confidence from 0 to 1.")

    @field_validator("intent")
    @classmethod
    def validate_supported_intent(cls, value: str) -> str:
        stripped = value.strip()
        if not is_supported_intent(stripped):
            raise ValueError(f"unsupported intent: {stripped}")
        return stripped


class MovieSQLResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str = Field(description="Short snake_case label for the detected user intent.")
    sql: str = Field(description="Exactly one safe PostgreSQL SELECT query using %s placeholders.")
    params: list[SQLParam] = Field(default_factory=list, description="Values for each %s placeholder in SQL order.")

    @field_validator("intent", "sql")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("value cannot be blank")
        return stripped

    @field_validator("sql")
    @classmethod
    def require_select_query(cls, value: str) -> str:
        if not value.lower().startswith("select"):
            raise ValueError("sql must start with SELECT")
        return value


class MovieAnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        description=(
            "An engaging, interesting fact-style answer based only on the user question, "
            "executed SQL, and returned database rows."
        )
    )
    highlights: list[str] = Field(
        default_factory=list,
        description="Exact answer phrases worth visually emphasizing, such as names, counts, titles, or numeric outcomes.",
        max_length=6,
    )
    is_answer_sufficient: bool = Field(
        default=True,
        description="Whether the returned rows directly and sufficiently answer the user's question.",
    )
    clarification_question: Optional[str] = Field(
        default=None,
        description="One concise clarifying question when the rows or question are not precise enough.",
    )
    follow_up_suggestions: list[str] = Field(
        default_factory=list,
        description="Short optional next-step questions the user can ask to refine or verify the answer.",
        max_length=3,
    )

    @field_validator("answer")
    @classmethod
    def strip_answer(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("answer cannot be blank")
        return stripped

    @field_validator("highlights")
    @classmethod
    def strip_highlights(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]

    @field_validator("clarification_question")
    @classmethod
    def strip_clarification_question(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("follow_up_suggestions")
    @classmethod
    def strip_follow_up_suggestions(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]


def movie_sql_response_schema_text() -> str:
    return json.dumps(MovieSQLResponse.model_json_schema(), indent=2)


def movie_intent_response_schema_text() -> str:
    return json.dumps(MovieIntentResponse.model_json_schema(), indent=2)


def movie_answer_response_schema_text() -> str:
    return json.dumps(MovieAnswerResponse.model_json_schema(), indent=2)
