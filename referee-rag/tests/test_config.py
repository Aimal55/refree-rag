"""Tests for pipeline configuration loading."""

from referee_rag.config import load_config


def test_baseline_config_advances_disabled() -> None:
    """The baseline config disables every advanced technique."""

    config = load_config("baseline")
    assert not config.hybrid
    assert not config.metadata_filter
    assert not config.decomposition
    assert not config.cross_ref
    assert not config.rerank
    assert not config.verify
