"""Offline tests for exact Gemini model availability validation."""

from types import SimpleNamespace

import pytest

from eval.model_check import (
    MissingConfiguredModelsError,
    check_configured_models,
    filtered_model_ids,
)
from referee_rag.config import load_config


class FakeModels:
    def __init__(self, model_names: list[str]) -> None:
        self.model_names = model_names

    def list(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self.model_names]


class FakeClient:
    def __init__(self, *, api_key: str, model_names: list[str]) -> None:
        assert api_key == "fake-key"
        self.models = FakeModels(model_names)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_model_filter_only_returns_flash_or_pro() -> None:
    """Only listed IDs containing the requested model families are selected."""

    assert filtered_model_ids(["text-embedding", "alpha-pro", "beta-flash"]) == [
        "alpha-pro",
        "beta-flash",
    ]


def test_configured_model_check_uses_fake_client(
    tmp_path, monkeypatch, capsys
) -> None:
    """The check prints available IDs, checks exact names, and never needs the network."""

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    config = load_config("baseline")

    class ConfiguredFakeClient(FakeClient):
        def __init__(self, *, api_key: str) -> None:
            super().__init__(
                api_key=api_key,
                model_names=[
                    f"models/{config.generator_model}",
                    f"models/{config.judge_model}",
                    "models/sample-pro-model",
                    "models/text-embedding",
                ],
            )

    check_configured_models(
        config,
        root=tmp_path,
        client_factory=ConfiguredFakeClient,
    )
    output = capsys.readouterr().out
    assert config.generator_model in output
    assert config.judge_model in output
    assert "text-embedding" not in output


def test_model_check_reports_missing_exact_id(tmp_path, monkeypatch) -> None:
    """A missing configured ID is a clear stop condition."""

    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key")
    config = load_config("baseline")

    class MissingJudgeClient(FakeClient):
        def __init__(self, *, api_key: str) -> None:
            super().__init__(
                api_key=api_key,
                model_names=[
                    f"models/{config.generator_model}",
                ],
            )

    with pytest.raises(MissingConfiguredModelsError) as error:
        check_configured_models(
            config,
            root=tmp_path,
            client_factory=MissingJudgeClient,
        )
    assert error.value.missing == [config.judge_model]
