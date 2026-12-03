"""Compare cumulative technique stages on the dev split with one shared model limiter."""

from __future__ import annotations

import json

from referee_rag.config import load_config
from referee_rag.generation.runtime import RateLimiter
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
RUN_NAMES = tuple(f"techniques_dev_35lite_{label}_v1" for label, _ in RUNS)


def build_matrix_configs(base: PipelineConfig) -> list[tuple[str, PipelineConfig]]:
    """Return one controlled baseline and cumulative technique configurations."""

    common = base.model_copy(
        update={
            "generator_model": MODEL_ID,
            "judge_model": MODEL_ID,
            "prompt_version": "gen_v2",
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


def _print_improvements(metrics_by_run: dict[str, dict]) -> None:
    baseline = metrics_by_run[RUN_NAMES[0]]
    previous = baseline
    print(
        "TECHNIQUE_DELTAS stage hit@5 delta_prev mrr delta_prev "
        "ruling_correct delta_prev citation_hit delta_prev"
    )
    for (label, _), run_name in zip(RUNS, RUN_NAMES, strict=True):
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
    combined = metrics_by_run[RUN_NAMES[-1]]
    print(
        "COMBINED_VS_BASELINE "
        f"hit@5={combined['retrieval_hit_at_5'] - baseline['retrieval_hit_at_5']:+.4f} "
        f"mrr={combined['mrr'] - baseline['mrr']:+.4f} "
        f"ruling_correct={_ruling_correct_rate(combined) - _ruling_correct_rate(baseline):+.4f} "
        f"citation_hit={combined['citation_hit'] - baseline['citation_hit']:+.4f}"
    )


def main() -> int:
    base = load_config("baseline")
    configs = build_matrix_configs(base)
    if len(configs) != len(RUN_NAMES):
        raise RuntimeError("The technique matrix and run names are inconsistent.")
    try:
        check_configured_models(configs[0][1], root=ROOT)
    except RuntimeError as error:
        print(f"MODEL_CHECK_BLOCKED: {error}")
        return 2

    shared_rate_limiters: dict[tuple[str, int], RateLimiter] = {}
    for (label, config), run_name in zip(configs, RUN_NAMES, strict=True):
        print(
            f"TECHNIQUE_RUN stage={label} name={run_name} split=dev "
            f"generator={config.generator_model} judge={config.judge_model}"
        )
        result = run_evaluation(
            config=config,
            name=run_name,
            split="dev",
            rate_limiters=shared_rate_limiters,
            models_checked=True,
        )
        if result != 0:
            print(f"MATRIX_STOPPED stage={label} status={result}")
            return result

    metrics_by_run = {run_name: _read_overall(run_name) for run_name in RUN_NAMES}
    _print_improvements(metrics_by_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
