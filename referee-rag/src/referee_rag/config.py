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
    return PipelineConfig.model_validate(data)
