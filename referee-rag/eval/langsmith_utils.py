"""Thin LangSmith dataset and experiment helpers."""

from collections.abc import Iterable

from langsmith import Client


def upload_dataset(name: str, items: Iterable[dict]) -> object:
    """Create or replace a LangSmith dataset from local examples."""

    client = Client()
    dataset = client.create_dataset(dataset_name=name)
    for item in items:
        client.create_example(inputs={"question": item["question"]}, outputs={"answer": item["expected_ruling"]}, dataset_id=dataset.id)
    return dataset


def run_experiment(dataset_name: str, name: str, runner: object) -> object:
    """Run a LangSmith evaluation experiment using a callable runner."""

    client = Client()
    dataset = client.read_dataset(dataset_name=dataset_name)
    return client.run_on_dataset(dataset_name=dataset_name, llm_or_chain_factory=runner, project_name=name)
