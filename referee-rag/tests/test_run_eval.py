"""Offline tests for evaluation selection and per-question accounting."""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

import eval.run_eval as eval_run
from eval.run_eval import (
    _build_result,
    _load_existing_rows,
    _make_generator,
    _make_judge,
    _read_golden_items,
    _select_stratified,
)
from eval.technique_matrix import RUNS, TECHNIQUE_FLAGS, build_matrix_configs
from referee_rag.config import load_config
from referee_rag.generation.answer import AnswerModel, JudgeModel
from referee_rag.generation.runtime import RateLimiter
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
            "_api_calls": 1,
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
    assert row["api_calls"] == 2


def test_dev_selection_does_not_validate_test_split_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    golden_path = tmp_path / "golden.jsonl"
    dev_row = _item("e01", "easy").model_dump(mode="json")
    test_row = {"id": "test-only-malformed", "split": "test"}
    golden_path.write_text(
        "\n".join(json.dumps(row) for row in (dev_row, test_row)) + "\n",
        encoding="utf-8",
    )
    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(eval_run, "GOLDEN_PATH", golden_path)
    monkeypatch.setattr(eval_run, "CHUNKS_PATH", chunks_path)

    assert [item.id for item in _read_golden_items(split="dev")] == ["e01"]


def test_eval_generator_and_judge_share_the_same_model_rate_limiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from referee_rag.generation import llm as llm_module

    monkeypatch.setattr(llm_module, "make_llm", lambda *_args, **_kwargs: FakeLLM())
    config = load_config("baseline").model_copy(
        update={
            "generator_model": "gemini-3.5-flash-lite",
            "judge_model": "gemini-3.5-flash-lite",
        }
    )
    limiter = RateLimiter(5)

    generator = _make_generator(config, tmp_path, rate_limiter=limiter)
    judge = _make_judge(config, tmp_path, rate_limiter=limiter)

    assert generator._limiter is limiter
    assert judge._limiter is limiter


def test_technique_matrix_changes_one_cumulative_flag_at_a_time() -> None:
    configs = build_matrix_configs(load_config("baseline"), temperature=0.0)
    assert [label for label, _ in configs] == [label for label, _ in RUNS]
    assert all(
        config.generator_model == config.judge_model == "gemini-3.5-flash-lite"
        and config.prompt_version == "gen_v2"
        and config.temperature == 0.0
        for _, config in configs
    )
    previous = {flag: False for flag in TECHNIQUE_FLAGS}
    for label, config in configs:
        current = {flag: getattr(config, flag) for flag in TECHNIQUE_FLAGS}
        changed = [flag for flag in TECHNIQUE_FLAGS if current[flag] != previous[flag]]
        if label == "baseline_gen_v2":
            assert not changed
        elif label == "combined":
            assert changed == ["verify"]
            assert all(current.values())
        else:
            assert len(changed) == 1
            assert current[changed[0]]
        previous = current


def test_technique_matrix_v2_names_are_distinct() -> None:
    from eval.technique_matrix import matrix_run_names

    assert matrix_run_names("v2") == tuple(
        f"techniques_dev_35lite_{label}_v2" for label, _ in RUNS
    )


def test_technique_matrix_stops_on_daily_quota(monkeypatch, capsys) -> None:
    from eval import technique_matrix
    from referee_rag.generation.runtime import DailyQuotaExhaustedError

    monkeypatch.setattr(technique_matrix, "check_configured_models", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        technique_matrix,
        "run_evaluation",
        lambda **_kwargs: (_ for _ in ()).throw(DailyQuotaExhaustedError("quota")),
    )

    assert technique_matrix.main(["--suffix", "test", "--temperature", "0"]) == 3
    assert "MATRIX_STOPPED stage=baseline_gen_v2 status=daily_quota" in capsys.readouterr().out
