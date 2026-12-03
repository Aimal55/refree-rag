"""Compare cumulative technique stages on the dev split with one shared model limiter."""

from __future__ import annotations

import argparse
import json
import re

from langchain_google_genai.chat_models import GoogleRateLimitError

from referee_rag.config import load_config
from referee_rag.generation.runtime import DailyQuotaExhaustedError, RateLimiter
from referee_rag.schemas import PipelineConfig

from .compare_runs import RESULTS_DIR
from .model_check import check_configured_models
from .run_eval import ROOT, run_evaluation

MODEL_ID = "gemini-3.5-flash-lite"
TECHNIQUE_FLAGS = (
    "source_priority",
    "hybrid",
    "rerank",
    "decomposition",
    "cross_ref",
    "verify",
)
RUNS = (
    ("baseline_gen_v2", {}),
    ("supersedes", {"source_priority": True}),
    ("hybrid", {"source_priority": True, "hybrid": True}),
    (
        "rerank",
        {"source_priority": True, "hybrid": True, "rerank": True},
    ),
    (
        "decomposition",
        {
            "source_priority": True,
            "hybrid": True,
            "rerank": True,
            "decomposition": True,
        },
    ),
    (
        "cross_ref",
        {
            "source_priority": True,
            "hybrid": True,
            "rerank": True,
            "decomposition": True,
            "cross_ref": True,
        },
    ),
    (
        "combined",
        {
            "source_priority": True,
            "hybrid": True,
            "rerank": True,
            "decomposition": True,
            "cross_ref": True,
            "verify": True,
        },
    ),
)


def matrix_run_names(suffix: str) -> tuple[str, ...]:
    """Build safe, non-overwriting result names for one matrix version."""

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", suffix):
        raise ValueError("The run suffix may contain only letters, numbers, '_' or '-'.")
    return tuple(
        f"techniques_dev_35lite_{label}_{suffix}" for label, _ in RUNS
    )


RUN_NAMES = matrix_run_names("v1")


def build_matrix_configs(
    base: PipelineConfig,
    *,
    temperature: float = 1.0,
) -> list[tuple[str, PipelineConfig]]:
    """Return one controlled baseline and cumulative technique configurations."""

    if not 0.0 <= temperature <= 2.0:
        raise ValueError("Temperature must be between 0 and 2.")
    common = base.model_copy(
        update={
            "generator_model": MODEL_ID,
            "judge_model": MODEL_ID,
            "prompt_version": "gen_v2",
            "temperature": temperature,
            **{flag: False for flag in TECHNIQUE_FLAGS},
        }
    )
    return [
        (label, common.model_copy(update=flags))
        for label, flags in RUNS
    ]


def _read_overall(run_name: str) -> dict:
    summary_path = RESULTS_DIR / run_name / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing completed summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary["overall"]
    if metrics["count"] != 48:
        raise ValueError(f"{run_name} is incomplete: {metrics['count']}/48 questions.")
    return metrics


def _ruling_correct_rate(metrics: dict) -> float:
    verdicts = metrics["ruling_correct"]
    return (
        verdicts["correct"] + 0.5 * verdicts["partially_correct"]
    ) / metrics["answerable_count"]


def _print_improvements(
    metrics_by_run: dict[str, dict],
    run_names: tuple[str, ...],
) -> None:
    baseline = metrics_by_run[run_names[0]]
    previous = baseline
    print(
        "TECHNIQUE_DELTAS stage hit@5 delta_prev mrr delta_prev "
        "ruling_correct delta_prev citation_hit delta_prev"
    )
    for (label, _), run_name in zip(RUNS, run_names, strict=True):
        metrics = metrics_by_run[run_name]
        if label == "baseline_gen_v2":
            print(
                f"{label} {metrics['retrieval_hit_at_5']:.4f} -- "
                f"{metrics['mrr']:.4f} -- {_ruling_correct_rate(metrics):.4f} -- "
                f"{metrics['citation_hit']:.4f} --"
            )
            continue
        print(
            f"{label} {metrics['retrieval_hit_at_5']:.4f} "
            f"{metrics['retrieval_hit_at_5'] - previous['retrieval_hit_at_5']:+.4f} "
            f"{metrics['mrr']:.4f} {metrics['mrr'] - previous['mrr']:+.4f} "
            f"{_ruling_correct_rate(metrics):.4f} "
            f"{_ruling_correct_rate(metrics) - _ruling_correct_rate(previous):+.4f} "
            f"{metrics['citation_hit']:.4f} "
            f"{metrics['citation_hit'] - previous['citation_hit']:+.4f}"
        )
        previous = metrics
    combined = metrics_by_run[run_names[-1]]
    print(
        "COMBINED_VS_BASELINE "
        f"hit@5={combined['retrieval_hit_at_5'] - baseline['retrieval_hit_at_5']:+.4f} "
        f"mrr={combined['mrr'] - baseline['mrr']:+.4f} "
        f"ruling_correct={_ruling_correct_rate(combined) - _ruling_correct_rate(baseline):+.4f} "
        f"citation_hit={combined['citation_hit'] - baseline['citation_hit']:+.4f}"
    )


def _is_daily_quota_failure(error: Exception) -> bool:
    if isinstance(error, DailyQuotaExhaustedError):
        return True
    if isinstance(error, GoogleRateLimitError):
        message = str(error).casefold()
        return any(
            marker in message
            for marker in ("daily quota", "per day", "per_day", "requestsperday")
        )
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="v1")
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        run_names = matrix_run_names(args.suffix)
        configs = build_matrix_configs(load_config("baseline"), temperature=args.temperature)
    except ValueError as error:
        parser.error(str(error))

    if len(configs) != len(run_names):
        raise RuntimeError("The technique matrix and run names are inconsistent.")
    try:
        check_configured_models(configs[0][1], root=ROOT)
    except RuntimeError as error:
        print(f"MODEL_CHECK_BLOCKED: {error}")
        return 2

    shared_rate_limiters: dict[tuple[str, int], RateLimiter] = {}
    for (label, config), run_name in zip(configs, run_names, strict=True):
        print(
            f"TECHNIQUE_RUN stage={label} name={run_name} split=dev "
            f"generator={config.generator_model} judge={config.judge_model} "
            f"temperature={config.temperature}"
        )
        try:
            result = run_evaluation(
                config=config,
                name=run_name,
                split="dev",
                rate_limiters=shared_rate_limiters,
                models_checked=True,
            )
        except (DailyQuotaExhaustedError, GoogleRateLimitError) as error:
            if not _is_daily_quota_failure(error):
                raise
            print(f"MATRIX_STOPPED stage={label} status=daily_quota")
            return 3
        if result != 0:
            print(f"MATRIX_STOPPED stage={label} status={result}")
            return result

    metrics_by_run = {run_name: _read_overall(run_name) for run_name in run_names}
    _print_improvements(metrics_by_run, run_names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
