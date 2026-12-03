"""Tests for pipeline configuration loading."""

from referee_rag.config import load_config


def test_baseline_config_advances_disabled() -> None:
    """The baseline config disables every advanced technique."""

    config = load_config("baseline")
    assert not config.hybrid
    assert not config.metadata_filter
    assert not config.source_priority
    assert not config.decomposition
    assert not config.cross_ref
    assert not config.rerank
    assert not config.verify


def test_source_priority_config_enables_only_requested_techniques() -> None:
    config = load_config("source_priority_v1")
    assert config.source_priority
    assert not config.metadata_filter
    assert config.prompt_version == "gen_v2"
    assert not config.hybrid
    assert not config.decomposition
    assert not config.cross_ref
    assert not config.rerank
    assert not config.verify
