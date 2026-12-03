"""Loading and validation of named pipeline configurations."""

from pathlib import Path

import yaml

from .schemas import PipelineConfig

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(name: str = "baseline") -> PipelineConfig:
    """Load a PipelineConfig from configs/<name>.yaml."""

    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown pipeline config: {name}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Pipeline config must be a mapping: {path}")

    for field in ("generator_model", "judge_model"):
        model = str(data.get(field, "")).strip()
        if not model or model.upper().startswith("FILL_ME"):
            raise ValueError(
                f"{path} must set {field} to a real model ID; replace the placeholder."
            )
    if int(data.get("max_concurrency", 0)) != 1:
        raise ValueError("The baseline only supports max_concurrency: 1.")
    if any(data.get(flag, False) for flag in (
        "hybrid", "decomposition", "cross_ref", "rerank", "verify"
    )):
        raise ValueError(
            "Hybrid search, decomposition, cross-reference expansion, reranking, "
            "and verification are not enabled in this config."
        )
    requests_per_minute = data.get("requests_per_minute")
    if not isinstance(requests_per_minute, dict) or any(
        int(requests_per_minute.get(role, 0)) < 1 for role in ("generator", "judge")
    ):
        raise ValueError("Set requests_per_minute for both generator and judge.")
    prices = data.get("prices_per_million_tokens")
    if not isinstance(prices, dict) or any(
        not isinstance(prices.get(role), dict)
        or any(key not in prices[role] for key in ("input", "output"))
        for role in ("generator", "judge")
    ):
        raise ValueError("Set input and output prices for generator and judge.")
    return PipelineConfig.model_validate(data)
