"""Offline smoke test for graph execution with fake dependencies."""

from referee_rag.generation.answer import AnswerModel
from referee_rag.pipeline import run_pipeline
from referee_rag.schemas import Chunk, PipelineConfig


class FakeRetriever:
    """Return one deterministic chunk without network access."""

    def retrieve(self, query: str, top_k: int, filters: dict | None = None) -> list[Chunk]:
        return [Chunk(id="fake-law", source="fake.pdf", law="1", clause="1", text="Fake context", score=1.0)]


class FakeStructured:
    """Invoke structured output and return a fake answer."""

    def invoke(self, messages: list) -> AnswerModel:
        return AnswerModel(
            ruling="Fake ruling",
            explanation="Fake explanation",
            abstained=False,
            confidence="high",
            citations=[],
        )


class FakeLLM:
    """Provide a LangChain-like structured-output interface."""

    def with_structured_output(self, schema: type) -> FakeStructured:
        return FakeStructured()


def test_pipeline_smoke() -> None:
    """The graph returns the public response model using fake dependencies."""

    response = run_pipeline("What is the ruling?", PipelineConfig(), FakeRetriever(), FakeLLM())
    assert response.ruling == "Fake ruling"
    assert len(response.retrieved_chunks) == 1
    assert {step.status for step in response.trace} <= {"done", "skipped"}
