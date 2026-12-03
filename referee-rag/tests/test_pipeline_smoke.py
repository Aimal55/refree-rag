"""Offline graph smoke tests with fake retrieval and model dependencies."""

from langchain_core.messages import AIMessage

from referee_rag.config import load_config
from referee_rag.generation.answer import AnswerModel
from referee_rag.pipeline import _langsmith_run_config, run_pipeline
from referee_rag.schemas import Chunk


class FakeRetriever:
    """Return one deterministic chunk without model or database access."""

    def __init__(self) -> None:
        self.filters = None

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, str | int | list[str | int]] | None = None,
    ) -> list[Chunk]:
        self.filters = filters
        return [
            Chunk(
                id="fake-law",
                source="fake.pdf",
                law="1",
                clause="1",
                text="Fake context",
                score=1.0,
            )
        ]


class FakeStructured:
    """Return a structured fake answer with token usage."""

    def invoke(self, messages: list) -> dict:
        return {
            "parsed": AnswerModel(
                ruling="Fake ruling",
                explanation="Fake explanation",
                abstained=False,
                confidence="high",
                cited_chunk_ids=["fake-law", "not-retrieved"],
            ),
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 3,
                    "output_tokens": 4,
                    "total_tokens": 7,
                },
            ),
            "parsing_error": None,
            "_llm_latency_ms": 12.5,
            "_wait_ms": 4.5,
        }


class FakeLLM:
    """Provide the structured-output interface expected by the graph."""

    def with_structured_output(
        self,
        schema: type,
        *,
        method: str = "json_schema",
        include_raw: bool = True,
    ) -> FakeStructured:
        assert method == "json_schema"
        assert include_raw
        return FakeStructured()


def test_pipeline_smoke_uses_fakes_and_reports_invalid_citations() -> None:
    """The graph returns answer details and marks IDs absent from retrieval."""

    retriever = FakeRetriever()
    response = run_pipeline(
        "What is the ruling?",
        load_config("baseline"),
        retriever,
        FakeLLM(),
    )
    assert response.ruling == "Fake ruling"
    assert response.input_tokens == 3
    assert response.output_tokens == 4
    assert response.llm_latency_ms == 12.5
    assert response.wait_ms == 4.5
    assert response.latency_ms == 17.0
    assert response.invalid_citation_ids == ["not-retrieved"]
    assert response.retrieved_chunks[0].id == "fake-law"
    assert [step.name for step in response.trace] == [
        "rewrite",
        "retrieve",
        "cross_ref",
        "generate",
        "verify",
    ]
    assert [step.status for step in response.trace] == [
        "skipped",
        "done",
        "skipped",
        "done",
        "skipped",
    ]
    assert retriever.filters is None


def test_pipeline_passes_only_explicit_enabled_metadata_filters() -> None:
    retriever = FakeRetriever()
    config = load_config("baseline").model_copy(update={"metadata_filter": True})
    run_pipeline(
        "What is the ruling?",
        config,
        retriever,
        FakeLLM(),
        metadata_filters={"law": "12"},
    )
    assert retriever.filters == {"law": "12"}


def test_langsmith_run_config_includes_agent_metadata(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_AGENT_ID", "fifa-rag")
    monkeypatch.setenv("LANGSMITH_AGENT_ENVIRONMENT", "local")

    assert _langsmith_run_config() == {
        "run_name": "referee-rag-query",
        "tags": ["fifa-rag", "local"],
        "metadata": {"agent_id": "fifa-rag", "environment": "local"},
    }
