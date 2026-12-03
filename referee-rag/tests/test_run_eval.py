"""Offline tests for evaluation selection and per-question accounting."""

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from eval.run_eval import _build_result, _load_existing_rows, _select_stratified
from referee_rag.config import load_config
from referee_rag.generation.answer import AnswerModel, JudgeModel
from referee_rag.schemas import Chunk, GoldenItem


class FakeRetriever:
    def retrieve(
        self,
        question: str,
        top_k: int,
        filters: dict[str, str | int | list[str | int]] | None = None,
    ) -> list[Chunk]:
        return [
            Chunk(
                id="fake-1",
                source="fake-source",
                law="1",
                clause="1",
                status="law",
                text="Fake context",
                score=0.9,
            )
        ]


class FakeInvoker:
    def __init__(self, schema: type) -> None:
        self.schema = schema

    def invoke(self, messages: Any) -> dict[str, Any]:
        if self.schema is AnswerModel:
            parsed = AnswerModel(
                ruling="Fake ruling",
                explanation="Fake explanation",
                abstained=False,
                confidence="high",
                cited_chunk_ids=["fake-1"],
            )
            input_tokens, output_tokens = 5, 6
            llm_latency_ms, wait_ms = 12.0, 4.0
        else:
            parsed = JudgeModel(verdict="correct", reason="The fake ruling matches.")
            input_tokens, output_tokens = 2, 1
            llm_latency_ms, wait_ms = 8.0, 3.0
        return {
            "parsed": parsed,
            "raw": AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            ),
            "parsing_error": None,
            "_llm_latency_ms": llm_latency_ms,
            "_wait_ms": wait_ms,
        }


class FakeLLM:
    def with_structured_output(
        self,
        schema: type,
        *,
        method: str = "json_schema",
        include_raw: bool = True,
    ) -> FakeInvoker:
        return FakeInvoker(schema)


def _item(item_id: str, difficulty: str) -> GoldenItem:
    return GoldenItem(
        id=item_id,
        difficulty=difficulty,
        category="fake-category",
        question="Fake question?",
        expected_ruling="Fake ruling",
        expected_citations=[{"source": "fake-source", "law": "1", "clause": "1"}],
        answerable=True,
        split="dev",
    )


def test_limit_selection_rotates_through_difficulties() -> None:
    """A three-question dev sample contains one item from every difficulty."""

    selected = _select_stratified(
        [
            _item("e01", "easy"),
            _item("e02", "easy"),
            _item("m01", "medium"),
            _item("b01", "brutal"),
        ],
        3,
    )
    assert [item.difficulty for item in selected] == ["easy", "medium", "brutal"]


def test_legacy_result_rows_are_not_mixed_with_latency_metrics(tmp_path) -> None:
    """Rows without timing attribution remain untouched and require a new run name."""

    path = tmp_path / "per_question.jsonl"
    legacy_row = {"id": "e01", "latency_ms": 100.0, "run_fingerprint": "fake"}
    original = json.dumps(legacy_row) + "\n"
    path.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="predates latency attribution"):
        _load_existing_rows(path, "fake")
    assert path.read_text(encoding="utf-8") == original


def test_result_accounts_for_generator_and_judge_tokens() -> None:
    """Fake graph and judge calls produce citation, latency and cost metrics."""

    row = _build_result(
        _item("e01", "easy"),
        [{"fake-1"}],
        load_config("baseline"),
        "fake-fingerprint",
        FakeRetriever(),
        FakeLLM(),
        FakeLLM(),
    )
    assert row["retrieval_hit_at_5"] == 1.0
    assert row["citation_recall"] == 1.0
    assert row["judge_verdict"] == "correct"
    assert row["input_tokens"] == 7
    assert row["output_tokens"] == 7
    assert row["llm_latency_ms"] == 20.0
    assert row["wait_ms"] == 7.0
    assert row["latency_ms"] == 27.0
    assert row["cost_usd"] == 0.0
    assert row["would_cost_usd"] > 0
