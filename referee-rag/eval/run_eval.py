"""Run the cached, dense-retrieval Gemini baseline evaluation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from referee_rag.config import load_config
from referee_rag.generation.answer import JudgeModel
from referee_rag.generation.prompts import (
    FAITHFULNESS_PROMPT_VERSION,
    JUDGE_PROMPT,
    JUDGE_RETRY_INSTRUCTION,
)
from referee_rag.generation.runtime import (
    CachedChatModel,
    DailyQuotaExhaustedError,
    RateLimiter,
    TransientModelRetriesExhausted,
)
from referee_rag.pipeline import run_pipeline
from referee_rag.schemas import GoldenItem, PipelineConfig

from .id_map import CHUNKS_PATH, GOLDEN_PATH, read_jsonl, resolve_citations
from .metrics import (
    abstention_accuracy,
    aggregate_metrics,
    citation_metrics,
    mean_reciprocal_rank,
    retrieval_hit_at_k,
)
from .metrics import (
    faithfulness as judge_faithfulness,
)
from .model_check import (
    MissingConfiguredModelsError,
    check_configured_models,
)

ROOT = Path(__file__).resolve().parents[1]
INDEX_MANIFEST_PATH = ROOT / "data" / "processed" / "index_manifest.json"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary_path, path)


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _read_golden_items(split: str | None = None) -> list[GoldenItem]:
    if not GOLDEN_PATH.is_file():
        raise FileNotFoundError(
            f"Required golden set is missing: {GOLDEN_PATH}. "
            "The example golden set is never used as a fallback."
        )
    if not CHUNKS_PATH.is_file():
        raise FileNotFoundError(f"Chunk file is missing: {CHUNKS_PATH}")
    raw_items = read_jsonl(GOLDEN_PATH)
    return [
        GoldenItem.model_validate(item)
        for item in raw_items
        if split is None or item.get("split") == split
    ]


def _resolved_groups(items: list[GoldenItem]) -> dict[str, list[set[str]]]:
    chunks = read_jsonl(CHUNKS_PATH)
    resolved_by_item: dict[str, list[set[str]]] = {}
    unresolved_all: list[dict[str, Any]] = []
    for item in items:
        resolved, unresolved = resolve_citations([item.model_dump()], chunks)
        resolved_by_item[item.id] = [
            set(citation["chunk_ids"]) for citation in resolved
        ]
        unresolved_all.extend(unresolved)
    if unresolved_all:
        details = "; ".join(
            f"{row['item_id']}:{row['source']}:{row['clause']}"
            for row in unresolved_all
        )
        raise ValueError(f"Golden citation resolver found unresolved citations: {details}")
    return resolved_by_item


def _select_smoke_items(items: list[GoldenItem]) -> list[GoldenItem]:
    dev_items = [item for item in items if item.split == "dev"]
    chosen: list[GoldenItem] = []
    for difficulty in ("easy", "medium", "brutal"):
        match = next((item for item in dev_items if item.difficulty == difficulty), None)
        if match is None:
            raise ValueError(f"No dev golden item is available for difficulty={difficulty}.")
        chosen.append(match)
    return chosen


def _select_stratified(items: list[GoldenItem], limit: int) -> list[GoldenItem]:
    grouped = {
        difficulty: [item for item in items if item.difficulty == difficulty]
        for difficulty in ("easy", "medium", "brutal")
    }
    selected: list[GoldenItem] = []
    while len(selected) < limit:
        added = False
        for difficulty in ("easy", "medium", "brutal"):
            if grouped[difficulty]:
                selected.append(grouped[difficulty].pop(0))
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
    return selected


def _ordered_rows(
    items: list[GoldenItem],
    rows_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [rows_by_id[item.id] for item in items if item.id in rows_by_id]


def _persist_progress(
    items: list[GoldenItem],
    rows_by_id: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    summary_path: Path,
    per_question_path: Path,
) -> None:
    rows = _ordered_rows(items, rows_by_id)
    _write_json(summary_path, _summary(rows, metadata))
    _write_jsonl(per_question_path, rows)


def _breakdown(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {key: aggregate_metrics(group) for key, group in sorted(groups.items())}


def _load_existing_rows(path: Path, fingerprint: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("run_fingerprint") != fingerprint:
                raise ValueError(
                    f"{path}:{line_number} belongs to a different configuration. "
                    "Use a new --name to avoid mixing evaluation runs."
                )
            missing_timing_fields = {"llm_latency_ms", "wait_ms", "latency_ms"} - row.keys()
            if missing_timing_fields:
                raise ValueError(
                    f"{path}:{line_number} predates latency attribution "
                    f"({', '.join(sorted(missing_timing_fields))}). "
                    "Use a new --name; the existing results were left unchanged."
                )
            item_id = str(row["id"])
            if item_id in rows:
                raise ValueError(f"Duplicate evaluation result for id={item_id}.")
            rows[item_id] = row
    return rows


def _price(
    config: PipelineConfig,
    role: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    prices = config.prices_per_million_tokens[role]
    return (
        input_tokens * prices["input"] + output_tokens * prices["output"]
    ) / 1_000_000


def _make_judge(
    config: PipelineConfig,
    root: Path,
    *,
    rate_limiter: RateLimiter | None = None,
) -> CachedChatModel:
    from referee_rag.generation.llm import make_llm

    model = make_llm(
        config.judge_model,
        temperature=config.temperature,
        thinking_level=config.thinking_level,
        max_output_tokens=config.max_output_tokens,
    )
    return CachedChatModel(
        model,
        model_name=config.judge_model,
        prompt_version=config.judge_prompt_version,
        temperature=config.temperature,
        cache_dir=root / config.llm_cache_path,
        requests_per_minute=config.requests_per_minute["judge"],
        retries=config.rate_limit_retries,
        rate_limiter=rate_limiter,
    )


def _make_generator(
    config: PipelineConfig,
    root: Path,
    *,
    rate_limiter: RateLimiter | None = None,
) -> CachedChatModel:
    from referee_rag.generation.llm import make_llm

    model = make_llm(
        config.generator_model,
        temperature=config.temperature,
        thinking_level=config.thinking_level,
        max_output_tokens=config.max_output_tokens,
    )
    return CachedChatModel(
        model,
        model_name=config.generator_model,
        prompt_version=config.prompt_version,
        temperature=config.temperature,
        cache_dir=root / config.llm_cache_path,
        requests_per_minute=config.requests_per_minute["generator"],
        retries=config.rate_limit_retries,
        rate_limiter=rate_limiter,
    )


def _judge_answer(
    judge: CachedChatModel,
    question: str,
    expected_ruling: str,
    ruling: str,
    explanation: str,
) -> tuple[str | None, str | None, int, int, int, float, float, int, str | None]:
    """Judge one answer, retrying malformed structured output once."""

    prompt = JUDGE_PROMPT.format(
        question=question,
        expected_ruling=expected_ruling,
        ruling=ruling,
        explanation=explanation,
    )
    structured = judge.with_structured_output(
        JudgeModel,
        method="json_schema",
        include_raw=True,
    )
    total_input = 0
    total_output = 0
    cache_hits = 0
    llm_latency_ms = 0.0
    wait_ms = 0.0
    api_calls = 0
    parse_error: str | None = None
    for attempt in range(2):
        result = structured.invoke([HumanMessage(content=prompt)])
        raw = result.get("raw") if isinstance(result, dict) else None
        usage = getattr(raw, "usage_metadata", None)
        if isinstance(usage, dict):
            total_input += int(usage.get("input_tokens", 0))
            total_output += int(usage.get("output_tokens", 0))
        if isinstance(result, dict) and result.get("_cache_hit"):
            cache_hits += 1
        if isinstance(result, dict):
            llm_latency_ms += float(result.get("_llm_latency_ms", 0.0))
            wait_ms += float(result.get("_wait_ms", 0.0))
            api_calls += int(result.get("_api_calls", 0))
        parse_error_value = result.get("parsing_error") if isinstance(result, dict) else None
        parsed = result.get("parsed") if isinstance(result, dict) else result
        if parse_error_value is None:
            try:
                model = (
                    parsed
                    if isinstance(parsed, JudgeModel)
                    else JudgeModel.model_validate(parsed)
                )
                return (
                    model.verdict,
                    model.reason,
                    total_input,
                    total_output,
                    cache_hits,
                    llm_latency_ms,
                    wait_ms,
                    api_calls,
                    None,
                )
            except (TypeError, ValueError) as error:
                parse_error = str(error)
        else:
            parse_error = str(parse_error_value)
        if attempt == 0:
            prompt += JUDGE_RETRY_INSTRUCTION
    return (
        None,
        None,
        total_input,
        total_output,
        cache_hits,
        llm_latency_ms,
        wait_ms,
        api_calls,
        parse_error,
    )


def _build_result(
    item: GoldenItem,
    expected_groups: list[set[str]],
    config: PipelineConfig,
    fingerprint: str,
    retriever: Any,
    generator: CachedChatModel,
    judge: CachedChatModel,
    faithfulness_judge: CachedChatModel | None = None,
) -> dict[str, Any]:
    answer = run_pipeline(
        item.question,
        config,
        retriever=retriever,
        llm=generator,
    )
    retrieved_ids = {chunk.id for chunk in answer.retrieved_chunks}
    ordered_retrieved_ids = [chunk.id for chunk in answer.retrieved_chunks]
    expected_ids = set().union(*expected_groups) if expected_groups else set()
    retrieval_hit = retrieval_hit_at_k(expected_ids, ordered_retrieved_ids, config.top_k)
    mrr = mean_reciprocal_rank(expected_ids, ordered_retrieved_ids)
    citation = citation_metrics(
        expected_groups,
        answer.cited_chunk_ids,
        retrieved_ids,
    )
    judge_verdict: str | None = None
    judge_reason: str | None = None
    judge_parse_error: str | None = None
    judge_input_tokens = 0
    judge_output_tokens = 0
    judge_cache_hits = 0
    judge_llm_latency_ms = 0.0
    judge_wait_ms = 0.0
    judge_api_calls = 0
    if item.answerable:
        if answer.abstained:
            judge_verdict = "incorrect"
            judge_reason = (
                "The system abstained on an answerable item, so the judge was skipped."
            )
        else:
            (
                judge_verdict,
                judge_reason,
                judge_input_tokens,
                judge_output_tokens,
                judge_cache_hits,
                judge_llm_latency_ms,
                judge_wait_ms,
                judge_api_calls,
                judge_parse_error,
            ) = _judge_answer(
                judge,
                item.question,
                item.expected_ruling,
                answer.ruling,
                answer.explanation,
            )
    faithfulness_result: dict[str, Any] | None = None
    if faithfulness_judge is not None and not answer.abstained:
        get_cited_chunks = getattr(retriever, "chunks_by_ids", None)
        cited_chunks = (
            get_cited_chunks(answer.cited_chunk_ids)
            if callable(get_cited_chunks)
            else []
        )
        faithfulness_result = judge_faithfulness(
            faithfulness_judge,
            answer.ruling,
            answer.explanation,
            cited_chunks,
        )
    faith_input = int(faithfulness_result["input_tokens"]) if faithfulness_result else 0
    faith_output = int(faithfulness_result["output_tokens"]) if faithfulness_result else 0
    faith_llm_latency = (
        float(faithfulness_result["llm_latency_ms"]) if faithfulness_result else 0.0
    )
    faith_wait = float(faithfulness_result["wait_ms"]) if faithfulness_result else 0.0
    input_tokens = answer.input_tokens + judge_input_tokens
    output_tokens = answer.output_tokens + judge_output_tokens
    llm_latency_ms = answer.llm_latency_ms + judge_llm_latency_ms
    wait_ms = answer.wait_ms + judge_wait_ms
    would_cost = _price(
        config,
        "generator",
        answer.input_tokens,
        answer.output_tokens,
    ) + _price(config, "judge", judge_input_tokens, judge_output_tokens)
    if faithfulness_result:
        input_tokens += faith_input
        output_tokens += faith_output
        llm_latency_ms += faith_llm_latency
        wait_ms += faith_wait
        would_cost += _price(config, "judge", faith_input, faith_output)
    row: dict[str, Any] = {
        "id": item.id,
        "difficulty": item.difficulty,
        "category": item.category,
        "split": item.split,
        "question": item.question,
        "expected_ruling": item.expected_ruling,
        "expected_clauses": [
            f"{citation.source}:{citation.clause}"
            for citation in item.expected_citations
        ],
        "answerable": item.answerable,
        "ruling": answer.ruling,
        "explanation": answer.explanation,
        "abstained": answer.abstained,
        "confidence": answer.confidence,
        "cited_chunk_ids": answer.cited_chunk_ids,
        "invalid_citation_ids": answer.invalid_citation_ids,
        "retrieved_chunks": [
            chunk.model_dump(mode="json") for chunk in answer.retrieved_chunks
        ],
        "retrieval_hit_at_5": float(retrieval_hit),
        "mrr": mrr,
        **citation,
        "abstention_accuracy": abstention_accuracy(item.answerable, answer.abstained),
        "judge_verdict": judge_verdict,
        "judge_reason": judge_reason,
        "judge_parse_error": judge_parse_error,
        "llm_latency_ms": llm_latency_ms,
        "wait_ms": wait_ms,
        "latency_ms": llm_latency_ms + wait_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "generator_input_tokens": answer.input_tokens,
        "generator_output_tokens": answer.output_tokens,
        "judge_input_tokens": judge_input_tokens,
        "judge_output_tokens": judge_output_tokens,
        "cost_usd": 0.0 if config.free_tier else would_cost,
        "would_cost_usd": would_cost,
        "cache_hits": (
            answer.cache_hits + judge_cache_hits
            + int(faithfulness_result["cache_hit"] if faithfulness_result else 0)
        ),
        "api_calls": answer.api_calls + (
            judge_api_calls
        ) + (
            int(faithfulness_result["api_calls"]) if faithfulness_result else 0
        ),
        "parse_error": answer.parse_error,
        "run_fingerprint": fingerprint,
        "faithfulness_verdict": (
            faithfulness_result["verdict"] if faithfulness_result else None
        ),
        "faithfulness_reason": (
            faithfulness_result["reason"] if faithfulness_result else None
        ),
    }
    return row


def _summary(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    by_split_difficulty: dict[str, Any] = {}
    for split in sorted({str(row["split"]) for row in rows}):
        by_split_difficulty[split] = _breakdown(
            [row for row in rows if row["split"] == split],
            "difficulty",
        )
    return {
        **metadata,
        "overall": aggregate_metrics(rows),
        "by_difficulty": _breakdown(rows, "difficulty"),
        "by_category": _breakdown(rows, "category"),
        "by_split": _breakdown(rows, "split"),
        "by_split_difficulty": by_split_difficulty,
        "judge_parse_error_count": sum(bool(row.get("judge_parse_error")) for row in rows),
        "answer_parse_error_count": sum(bool(row.get("parse_error")) for row in rows),
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print("SUMMARY_OVERALL")
    print(json.dumps(summary["overall"], sort_keys=True))
    for heading in ("by_difficulty", "by_category", "by_split"):
        print(heading.upper())
        for key, metrics in summary[heading].items():
            print(f"{key} {json.dumps(metrics, sort_keys=True)}")
    print("RESULTS_BY_SPLIT_AND_DIFFICULTY")
    print(
        "split difficulty correct partially_correct incorrect citation_hit "
        "citation_recall invalid_citation_rate abstention_accuracy "
        "false_abstain_rate retrieval_hit_at_5 mean_latency_ms mean_wait_ms"
    )
    for split, groups in summary["by_split_difficulty"].items():
        for difficulty, metrics in groups.items():
            verdicts = metrics["ruling_correct"]
            values = (
                split,
                difficulty,
                verdicts["correct"],
                verdicts["partially_correct"],
                verdicts["incorrect"],
                metrics["citation_hit"],
                metrics["citation_recall"],
                metrics["invalid_citation_rate"],
                metrics["abstention_accuracy"],
                metrics["false_abstain_rate"],
                metrics["retrieval_hit_at_5"],
                metrics["mean_latency_ms"],
                metrics["mean_wait_ms"],
            )
            print(" ".join("NA" if value is None else str(value) for value in values))


def _print_incorrect_dev(rows: list[dict[str, Any]]) -> None:
    incorrect = [
        row
        for row in rows
        if row["split"] == "dev"
        and row["answerable"]
        and row["judge_verdict"] == "incorrect"
    ]
    print(f"INCORRECT_DEV_ANSWERS count={len(incorrect)}")
    for row in incorrect:
        question = " ".join(str(row["question"]).split())
        question = question[:120] + ("..." if len(question) > 120 else "")
        expected = " ".join(str(row["expected_ruling"]).split())
        ruling = " ".join(str(row["ruling"]).split())
        print(
            f"id={row['id']} question={question} "
            f"expected={expected} system={ruling}"
        )


def _print_smoke_result(item: GoldenItem, row: dict[str, Any]) -> None:
    print(f"SMOKE id={item.id} difficulty={item.difficulty}")
    print(f"question={item.question}")
    print(f"ruling={row['ruling']}")
    print(f"abstained={row['abstained']}")
    print(f"cited_ids={row['cited_chunk_ids']}")
    print(f"expected_clauses={row['expected_clauses']}")
    print(
        f"tokens=input:{row['input_tokens']} output:{row['output_tokens']} "
        f"llm_latency_ms={row['llm_latency_ms']:.1f} "
        f"wait_ms={row['wait_ms']:.1f} latency_ms={row['latency_ms']:.1f}"
    )
    print(
        f"judge_verdict={row['judge_verdict']} "
        f"judge_reason={row['judge_reason'] or row['judge_parse_error'] or 'not judged'}"
    )


def run_evaluation(
    *,
    config: PipelineConfig,
    name: str,
    split: str,
    limit: int | None = None,
    smoke: bool = False,
    langsmith: bool = False,
    faithfulness_enabled: bool = False,
    rate_limiters: dict[tuple[str, int], RateLimiter] | None = None,
    models_checked: bool = False,
) -> int:
    items = _read_golden_items(split=None if split == "all" else split)
    expected_by_item = _resolved_groups(items)
    selected = (
        _select_smoke_items(items)
        if smoke
        else [item for item in items if split == "all" or item.split == split]
    )
    if limit is not None:
        selected = (
            _select_stratified(selected, limit)
            if split == "dev"
            else selected[:limit]
        )
    if not selected:
        raise ValueError(f"No golden questions selected for split={split}.")

    if not INDEX_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Index manifest is missing: {INDEX_MANIFEST_PATH}")
    index_manifest = _read_json(INDEX_MANIFEST_PATH)
    git_commit = _git_commit()
    config_data = config.model_dump(mode="json")
    metadata = {
        "name": name,
        "embedding_model": index_manifest.get("embedding_model"),
        "chunking_version": index_manifest.get("chunking_version"),
        "git_commit": git_commit,
        "index_manifest": index_manifest,
        "prompt_versions": {
            "generation": config.prompt_version,
            "judge": config.judge_prompt_version,
        },
    }
    fingerprint_data = {
        "config": config_data,
        "metadata": metadata,
        "golden_ids": [item.id for item in items],
    }
    fingerprint = json.dumps(fingerprint_data, sort_keys=True, ensure_ascii=False)
    import hashlib

    fingerprint = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()

    output_dir = ROOT / "eval" / "results" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    config_output = {
        **config_data,
        **metadata,
        "run_fingerprint": fingerprint,
    }
    config_path = output_dir / "config.json"
    if config_path.exists():
        current = _read_json(config_path)
        if current.get("run_fingerprint") != fingerprint:
            raise ValueError(
                f"{config_path} belongs to a different evaluation. Use a new --name."
            )
    else:
        _write_json(config_path, config_output)

    per_question_path = output_dir / "per_question.jsonl"
    existing = _load_existing_rows(per_question_path, fingerprint)
    if not models_checked:
        try:
            check_configured_models(config, root=ROOT)
        except MissingConfiguredModelsError as error:
            print(f"MODEL_CHECK_FAILED missing={error.missing}")
            return 2
        except RuntimeError as error:
            print(f"MODEL_CHECK_BLOCKED: {error}")
            return 2

    tracing_enabled = (
        bool(os.environ.get("LANGSMITH_API_KEY"))
        and os.environ.get("LANGSMITH_TRACING", "").casefold() in {"true", "1", "yes"}
    )
    if not tracing_enabled:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ.pop("LANGCHAIN_TRACING_V2", None)
    print(f"LANGSMITH_TRACING_ENABLED={str(tracing_enabled).lower()}")

    from referee_rag.pipeline import _default_retriever

    shared_rate_limiters = rate_limiters if rate_limiters is not None else {}

    def rate_limiter_for(role: str, model_name: str) -> RateLimiter:
        requests_per_minute = config.requests_per_minute[role]
        key = (model_name, requests_per_minute)
        if key not in shared_rate_limiters:
            shared_rate_limiters[key] = RateLimiter(requests_per_minute)
        return shared_rate_limiters[key]

    generator = _make_generator(
        config,
        ROOT,
        rate_limiter=rate_limiter_for("generator", config.generator_model),
    )
    judge = _make_judge(
        config,
        ROOT,
        rate_limiter=rate_limiter_for("judge", config.judge_model),
    )
    faithfulness_judge = (
        judge.for_prompt(FAITHFULNESS_PROMPT_VERSION)
        if faithfulness_enabled
        else None
    )
    retriever = _default_retriever(config)
    processed_count = 0
    cached_call_count = 0
    try:
        for position, item in enumerate(selected, start=1):
            if item.id in existing:
                row = existing[item.id]
                cached_call_count += int(row.get("cache_hits", 0))
                print(
                    f"progress={position}/{len(selected)} id={item.id} "
                    f"status=already_complete cached_calls={row.get('cache_hits', 0)}"
                )
                if smoke:
                    _print_smoke_result(item, row)
                continue
            try:
                row = _build_result(
                    item,
                    expected_by_item[item.id],
                    config,
                    fingerprint,
                    retriever,
                    generator,
                    judge,
                    faithfulness_judge,
                )
            except DailyQuotaExhaustedError as error:
                print(
                    f"DAILY_QUOTA_STOPPED: {error} "
                    "Progress is saved; rerun the same command to resume later."
                )
                _persist_progress(
                    items,
                    existing,
                    metadata,
                    output_dir / "summary.json",
                    per_question_path,
                )
                return 3
            except TransientModelRetriesExhausted as error:
                print(
                    f"TRANSIENT_MODEL_FAILURE: {error} "
                    "Progress is saved; rerun the same command to resume."
                )
                _persist_progress(
                    items,
                    existing,
                    metadata,
                    output_dir / "summary.json",
                    per_question_path,
                )
                return 4
            existing[item.id] = row
            processed_count += 1
            cached_call_count += int(row["cache_hits"])
            rows = _ordered_rows(items, existing)
            _write_jsonl(per_question_path, rows)
            print(
                f"progress={position}/{len(selected)} id={item.id} "
                f"status=complete cached_calls={row['cache_hits']}"
            )
            if smoke:
                _print_smoke_result(item, row)
    finally:
        retriever.close()

    rows = _ordered_rows(items, existing)
    summary = _summary(rows, metadata)
    _write_json(output_dir / "summary.json", summary)
    print(f"completed_questions={len(rows)} new_questions={processed_count}")
    print(f"cached_llm_calls_served={cached_call_count}")
    _print_summary(summary)
    if split == "all" and len(rows) == len(items):
        _print_incorrect_dev(rows)
    if langsmith:
        _run_langsmith_if_requested(name, items, rows, output_dir)
    return 0


def _run_langsmith_if_requested(
    name: str,
    items: list[GoldenItem],
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    if not os.environ.get("LANGSMITH_API_KEY") or os.environ.get(
        "LANGSMITH_TRACING", ""
    ).casefold() not in {"true", "1", "yes"}:
        print("LANGSMITH_SKIPPED: LANGSMITH_API_KEY and LANGSMITH_TRACING are required.")
        return
    row_by_id = {row["id"]: row for row in rows}
    if any(item.id not in row_by_id for item in items):
        print("LANGSMITH_SKIPPED: run the complete golden set before uploading an experiment.")
        return

    from langsmith import Client, evaluate

    client = Client()
    dataset_name = f"{name}_golden_set"
    datasets = list(client.list_datasets(dataset_name=dataset_name))
    if datasets:
        dataset = datasets[0]
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Golden set for the referee-rag evaluation baseline.",
        )
    existing_examples = list(client.list_examples(dataset_id=dataset.id))
    existing_ids = {
        str(example.inputs.get("id"))
        for example in existing_examples
        if isinstance(example.inputs, dict) and example.inputs.get("id") is not None
    }
    for item in items:
        if item.id in existing_ids:
            continue
        client.create_example(
            inputs={"id": item.id, "question": item.question},
            outputs={
                "expected_ruling": item.expected_ruling,
                "answerable": item.answerable,
            },
            dataset_id=dataset.id,
        )

    def cached_target(inputs: dict[str, Any]) -> dict[str, Any]:
        row = row_by_id[str(inputs["id"])]
        return {
            "ruling": row["ruling"],
            "explanation": row["explanation"],
            "abstained": row["abstained"],
        }

    evaluate(
        cached_target,
        data=dataset_name,
        experiment_prefix=name,
        metadata={"result_dir": str(output_dir)},
    )
    print(f"LANGSMITH_EXPERIMENT_CREATED name={name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument(
        "--faithfulness",
        action="store_true",
        help="Add one cached judge call for each non-abstained answer.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one dev item from each difficulty: easy, medium and brutal.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.smoke and args.split not in {"all", "dev"}:
        parser.error("--smoke only runs dev items.")
    smoke_run = args.smoke or (args.limit == 3 and args.split == "dev")
    try:
        config = load_config(args.config)
        return run_evaluation(
            config=config,
            name=args.name,
            split="dev" if smoke_run else args.split,
            limit=args.limit,
            smoke=smoke_run,
            langsmith=args.langsmith,
            faithfulness_enabled=args.faithfulness,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"EVALUATION_BLOCKED: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
