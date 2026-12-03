"""Fake-only tests for query rewriting, expansion, verification, and faithfulness."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from eval.metrics import faithfulness
from referee_rag import config_tools
from referee_rag.config import load_config
from referee_rag.generation.answer import AnswerModel, FaithfulnessModel, format_context
from referee_rag.generation.decompose import RewriteQueries, parse_rewrite_result
from referee_rag.generation.verify import (
    CitedChunkSupport,
    VerificationResult,
    verification_passed,
)
from referee_rag.graph.nodes import rewrite_node, verify_node
from referee_rag.retrieval.expand import expand_cross_references, resolve_cross_reference
from referee_rag.retrieval.hybrid import reciprocal_rank_fusion
from referee_rag.schemas import Chunk


def _chunk(
    chunk_id: str,
    *,
    law: str = "12",
    clause: str = "12.3",
    status: str = "law",
    source: str = "laws_book",
    supersedes: list[str] | None = None,
    text: str = "Fake chunk text",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        source=source,
        law=law,
        clause=clause,
        status=status,
        text=text,
        supersedes=supersedes or [],
    )


class _Invoker:
    def __init__(self, value: object) -> None:
        self.value = value

    def invoke(self, _model_input: Any) -> object:
        return self.value


class _SequenceModel:
    def __init__(self, values: list[object]) -> None:
        self.values = list(values)
        self.calls = 0
        self.inputs: list[Any] = []

    def with_structured_output(
        self,
        schema: type[BaseModel],
        *,
        method: str = "json_schema",
        include_raw: bool = True,
    ) -> _Invoker:
        assert method == "json_schema"
        assert include_raw
        value = self.values.pop(0)

        class CaptureInvoker(_Invoker):
            def invoke(inner_self, model_input: Any) -> object:
                self.calls += 1
                self.inputs.append(model_input)
                return inner_self.value

        return CaptureInvoker(value)


class _FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def retrieve_ranked(self, _query: str, top_k: int, filters=None) -> list[Chunk]:
        return self.chunks[:top_k]

    def retrieve(self, _query: str, top_k: int, filters=None) -> list[Chunk]:
        return self.chunks[:top_k]

    def expand_supersedes(self, ranked: list[Chunk]) -> list[Chunk]:
        return ranked

    def all_indexed_chunks(self) -> list[Chunk]:
        return self.chunks


def _verification(passed: bool) -> VerificationResult:
    return VerificationResult(
        cited_chunks=[
            CitedChunkSupport(
                chunk_id="fake-12.3",
                support="supports" if passed else "does_not_support",
            )
        ],
        fully_supported=passed,
        special_status_described=True,
        reason="Fake verifier reason.",
    )


def _verify_state(config, chunk: Chunk, *, abstained: bool = False) -> dict:
    config = config.model_copy(update={"cross_ref": False, "source_priority": False})
    return {
        "question": "Fake question?",
        "config": config,
        "query_variants": ["Fake question?"],
        "ranked_chunks": [chunk],
        "chunks": [chunk],
        "ruling": "Fake ruling.",
        "explanation": "Fake explanation.",
        "abstained": abstained,
        "cited_chunk_ids": [] if abstained else [chunk.id],
        "trace": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_hits": 0,
        "api_calls": 0,
        "llm_latency_ms": 0.0,
        "wait_ms": 0.0,
    }


def test_rewrite_node_keeps_original_and_truncates_to_three() -> None:
    cases = [
        (["rewrite"], ["original", "rewrite"]),
        (["original", "rewrite"], ["original", "rewrite"]),
        (["original", "one", "two"], ["original", "one", "two"]),
        (["one", "two", "three", "four"], ["original", "one", "two"]),
    ]
    for generated, expected in cases:
        model = _SequenceModel([{"parsed": {"queries": generated}}])
        state = {
            "question": "original",
            "config": load_config("decomp_v1"),
            "trace": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_hits": 0,
            "api_calls": 0,
            "llm_latency_ms": 0.0,
            "wait_ms": 0.0,
        }
        result = rewrite_node(model)(state)
        assert result["query_variants"] == expected
        assert len(result["query_variants"]) <= 3
        assert result["trace"][0].status == "done"


def test_rewrite_parse_error_falls_back_to_original_and_is_traced() -> None:
    model = _SequenceModel([{"parsed": None, "parsing_error": "fake parse error"}])
    state = {
        "question": "original",
        "config": load_config("decomp_v1"),
        "trace": [],
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_hits": 0,
        "api_calls": 0,
        "llm_latency_ms": 0.0,
        "wait_ms": 0.0,
    }
    result = rewrite_node(model)(state)
    assert result["query_variants"] == ["original"]
    assert result["parse_error"] == "fake parse error"
    assert result["trace"][0].status == "error"
    assert "queries=['original']" in result["trace"][0].detail


def test_parse_rewrite_result_retains_original_even_when_last() -> None:
    queries, error = parse_rewrite_result(
        {"parsed": RewriteQueries(queries=["one", "two", "original", "extra"])},
        "original",
    )
    assert queries == ["original", "one", "two"]
    assert error is None


def test_rrf_merges_rankings_with_reciprocal_order() -> None:
    first, second, third = (_chunk(f"fake-{i}") for i in range(1, 4))
    fused = reciprocal_rank_fusion(
        [[first, second], [second, first], [third, second]],
        k=60,
        limit=2,
    )
    assert [chunk.id for chunk in fused] == ["fake-2", "fake-1"]
    assert fused[0].score > fused[1].score


def test_whole_law_reference_resolves_to_first_section() -> None:
    chunks = [
        _chunk("law12-4", clause="12.4"),
        _chunk("law12-1", clause="12.1"),
        _chunk("law12-title", clause="12.0"),
    ]
    resolved = resolve_cross_reference(
        {"target_kind": "law", "target_law": "12"},
        chunks,
    )
    assert resolved is not None
    assert resolved.id == "law12-1"


def test_named_var_protocol_resolves_to_its_indexed_chunk() -> None:
    protocol = _chunk(
        "fake-var-protocol",
        clause="var_protocol",
        status="var_protocol",
    )
    resolved = resolve_cross_reference(
        {"target_kind": "protocol", "target_protocol": "var_protocol"},
        [protocol],
    )
    assert resolved is not None
    assert resolved.id == "fake-var-protocol"


def test_cross_reference_expansion_caps_deduplicates_and_marks_labels() -> None:
    source1 = _chunk("source-1", law="8", clause="8.1")
    source2 = _chunk("source-2", law="8", clause="8.2")
    source3 = _chunk("source-3", law="8", clause="8.3")
    target1 = _chunk("target-12-1", law="12", clause="12.1")
    target2 = _chunk("target-12-4", law="12", clause="12.4")
    target3 = _chunk("target-16-1", law="16", clause="16.1")
    target4 = _chunk("target-protocol", clause="notes:fake_protocol", status="protocol")
    edges = [
        {"source_chunk_id": "source-1", "target_kind": "law", "target_law": "12"},
        {
            "source_chunk_id": "source-1",
            "target_kind": "clause",
            "target_law": "12",
            "target_clause": "12.4",
        },
        {"source_chunk_id": "source-1", "target_kind": "law", "target_law": "12"},
        {
            "source_chunk_id": "source-2",
            "target_kind": "clause",
            "target_law": "16",
            "target_clause": "16.1",
        },
        {
            "source_chunk_id": "source-3",
            "target_kind": "protocol",
            "target_protocol": "notes:fake_protocol",
        },
    ]
    context, added_ids = expand_cross_references(
        [source1, source2, source3],
        [source1, source2, source3, target3],
        edges,
        [source1, source2, source3, target1, target2, target3, target4],
    )
    assert added_ids == ["target-12-1", "target-12-4", "target-protocol"]
    assert len(added_ids) == 3
    assert all("cross_ref" in chunk.found_by for chunk in context[-3:])
    assert context[0].references == ["target-12-1", "target-12-4"]
    assert "references: target-12-1, target-12-4" in format_context(context)


def test_cross_reference_per_source_cap_is_two() -> None:
    source = _chunk("source", law="8", clause="8.1")
    targets = [_chunk(f"target-{i}", law="12", clause=f"12.{i}") for i in range(1, 5)]
    edges = [
        {
            "source_chunk_id": "source",
            "target_kind": "clause",
            "target_law": "12",
            "target_clause": target.clause,
        }
        for target in targets
    ]
    context, added = expand_cross_references(
        [source],
        [source],
        edges,
        [source, *targets],
        max_per_source=2,
    )
    assert added == ["target-1", "target-2"]
    assert context[0].references == ["target-1", "target-2"]


def test_verification_pass_requires_all_cited_chunks_supported() -> None:
    assert verification_passed(_verification(True))
    assert not verification_passed(_verification(False))


def test_verification_context_contains_only_cited_fake_text_and_amendment_labels() -> None:
    circular = _chunk(
        "fake-circular",
        source="circular_fake",
        supersedes=["fake-book"],
        text="Fake circular text.",
    )
    book = _chunk("fake-book", text="Fake book text.")
    unrelated = _chunk("fake-unrelated", text="Uncited fake text.")
    from referee_rag.generation.verify import format_verification_context

    context = format_verification_context([circular, book], [circular, book, unrelated])
    assert "Fake circular text." in context
    assert "Fake book text." in context
    assert "Uncited fake text." not in context
    assert "amends: fake-book" in context
    assert "amended_by: fake-circular" in context


def test_verifier_passes_without_retry() -> None:
    chunk = _chunk("fake-12.3")
    model = _SequenceModel([{"parsed": _verification(True)}])
    state = _verify_state(load_config("verify_v1"), chunk)
    result = verify_node(
        model, _SequenceModel([]), _FakeRetriever([chunk]), Path("unused.db")
    )(state)
    assert result["verified"] is True
    assert result["retried"] is False
    assert model.calls == 1


def test_verifier_retries_once_then_passes() -> None:
    chunk = _chunk("fake-12.3")
    verifier = _SequenceModel([{"parsed": _verification(False)}, {"parsed": _verification(True)}])
    generator = _SequenceModel([
        {
            "parsed": AnswerModel(
                ruling="Fake retry ruling.",
                explanation="Fake retry explanation.",
                abstained=False,
                confidence="high",
                cited_chunk_ids=[chunk.id],
            )
        }
    ])
    state = _verify_state(load_config("verify_v1"), chunk)
    result = verify_node(
        verifier, generator, _FakeRetriever([chunk]), Path("unused.db")
    )(state)
    assert result["verified"] is True
    assert result["retried"] is True
    assert verifier.calls == 2
    assert generator.calls == 1


def test_verifier_fails_twice_and_abstains_after_one_retry() -> None:
    chunk = _chunk("fake-12.3")
    verifier = _SequenceModel([{"parsed": _verification(False)}, {"parsed": _verification(False)}])
    generator = _SequenceModel([
        {
            "parsed": AnswerModel(
                ruling="Fake retry ruling.",
                explanation="Fake retry explanation.",
                abstained=False,
                confidence="high",
                cited_chunk_ids=[chunk.id],
            )
        }
    ])
    state = _verify_state(load_config("verify_v1"), chunk)
    result = verify_node(
        verifier, generator, _FakeRetriever([chunk]), Path("unused.db")
    )(state)
    assert result["abstained"] is True
    assert result["explanation"] == "the retrieved rules do not support a confident answer"
    assert result["verified"] is False
    assert result["retried"] is True
    assert generator.calls == 1
    assert verifier.calls == 2


def test_original_abstention_skips_verifier() -> None:
    chunk = _chunk("fake-12.3")
    verifier = _SequenceModel([])
    state = _verify_state(load_config("verify_v1"), chunk, abstained=True)
    result = verify_node(
        verifier, _SequenceModel([]), _FakeRetriever([chunk]), Path("unused.db")
    )(state)
    assert result["verified"] is None
    assert result["retried"] is False
    assert verifier.calls == 0


def test_faithfulness_uses_fake_cited_chunk_text_only() -> None:
    cited = _chunk("cited-fake", text="Fake cited evidence.")
    model = _SequenceModel([
        {
            "parsed": FaithfulnessModel(
                verdict="supported",
                reason="The fake evidence supports the answer.",
            )
        }
    ])
    result = faithfulness(model, "Fake ruling.", "Fake explanation.", [cited])
    prompt = model.inputs[0][0].content
    assert result["verdict"] == "supported"
    assert "Fake cited evidence." in prompt
    assert "not-cited" not in prompt


def test_technique_configs_change_only_the_next_flag() -> None:
    for parent_name, child_name, flag in (
        ("rerank_v1", "decomp_v1", "decomposition"),
        ("decomp_v1", "crossref_v1", "cross_ref"),
        ("crossref_v1", "verify_v1", "verify"),
    ):
        parent = load_config(parent_name).model_dump(mode="json")
        child = load_config(child_name).model_dump(mode="json")
        assert parent.pop(flag) is False
        assert child.pop(flag) is True
        assert parent == child


def test_config_tools_derives_only_named_boolean_flags(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = config_tools.CONFIG_DIR / "baseline.yaml"
    parent_data = source.read_text(encoding="utf-8")
    (tmp_path / "parent.yaml").write_text(parent_data, encoding="utf-8")
    monkeypatch.setattr(config_tools, "CONFIG_DIR", tmp_path)
    derived = config_tools.derive_config(
        "parent", "child", ["decomposition=true", "cross_ref=true"]
    )
    import yaml

    parent = yaml.safe_load((tmp_path / "parent.yaml").read_text(encoding="utf-8"))
    child = yaml.safe_load(derived.read_text(encoding="utf-8"))
    assert child["decomposition"] is True
    assert child["cross_ref"] is True
    parent.update(decomposition=True, cross_ref=True)
    assert child == parent
