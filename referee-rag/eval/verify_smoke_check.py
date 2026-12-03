"""Run the requested four-question dev verification smoke test without judging."""

from __future__ import annotations

from referee_rag.config import load_config
from referee_rag.generation.runtime import (
    DailyQuotaExhaustedError,
    TransientModelRetriesExhausted,
)
from referee_rag.pipeline import run_pipeline

from .run_eval import _read_golden_items

SMOKE_IDS = ("m02", "b01", "e17", "m12")


def _short_question(question: str, word_limit: int = 12) -> str:
    words = question.split()
    return " ".join(words[:word_limit]) + ("..." if len(words) > word_limit else "")


def main() -> int:
    items = {
        item.id: item
        for item in _read_golden_items(split="dev")
        if item.split == "dev" and item.id in SMOKE_IDS
    }
    if set(items) != set(SMOKE_IDS):
        raise ValueError("The four requested smoke questions must exist in the dev split.")

    config = load_config("verify_v1")
    total_calls = 0
    for item_id in SMOKE_IDS:
        item = items[item_id]
        try:
            answer = run_pipeline(item.question, config)
        except DailyQuotaExhaustedError as error:
            print(f"DAILY_QUOTA_STOPPED id={item_id} error={error}")
            print(f"completed_questions={SMOKE_IDS.index(item_id)}")
            return 3
        except TransientModelRetriesExhausted as error:
            print(f"TRANSIENT_MODEL_FAILURE id={item_id} error={error}")
            print(f"completed_questions={SMOKE_IDS.index(item_id)}")
            return 4
        total_calls += answer.api_calls
        print(
            f"SMOKE id={item.id} question={_short_question(item.question)!r} "
            f"ruling={answer.ruling!r} abstained={answer.abstained} "
            f"verified={answer.verified} "
            f"verification_reason={answer.verification_reason!r} "
            f"retried={answer.retried} final_context_ids={answer.final_context_ids} "
            f"input_tokens={answer.input_tokens} output_tokens={answer.output_tokens} "
            f"llm_latency_ms={answer.llm_latency_ms:.1f} "
            f"api_calls={answer.api_calls}"
        )
    print(f"TOTAL_GEMINI_CALLS={total_calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
