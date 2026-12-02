from __future__ import annotations

import json
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from ..schemas import Chunk


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Ingestion config must be a mapping: {path}")
    for key in (
        "embedding_model",
        "embedding_cache_path",
        "qdrant_local_path",
        "qdrant_collection",
    ):
        if not config.get(key):
            raise ValueError(f"Missing ingestion setting: {key}")
    return config


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def selected_chunks(chunks: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [dict(chunk) for chunk in chunks if chunk.get("index_by_default") is True]
    if not selected:
        raise ValueError("No chunks have index_by_default=true.")
    if len({chunk.get("id") for chunk in selected}) != len(selected):
        raise ValueError("Selected chunks contain duplicate ids.")
    return selected


def embedding_input(chunk: dict[str, Any]) -> str:
    return f"{str(chunk.get('context', '')).strip()}\n{str(chunk['text'])}"


def open_local_client(path: Path) -> QdrantClient:
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def replace_collection(
    client: QdrantClient,
    collection: str,
    chunks: list[dict[str, Any]],
    vectors: list[Any],
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("The embedding count does not match the selected chunk count.")
    if not chunks:
        raise ValueError("Cannot create an empty vector collection.")
    dimension = len(vectors[0])
    if dimension == 0 or any(len(vector) != dimension for vector in vectors):
        raise ValueError("Embedding vectors have inconsistent dimensions.")
    if client.collection_exists(collection):
        raise RuntimeError(
            f"Collection already exists: {collection}. Reset it before indexing."
        )
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, str(chunk["id"]))),
            vector=vector.tolist() if hasattr(vector, "tolist") else list(vector),
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=collection, points=points, wait=True)
    return dimension


def query_vector(model: TextEmbedding, text: str) -> list[float]:
    vectors = list(model.query_embed([text], batch_size=1))
    if len(vectors) != 1:
        raise RuntimeError("FastEmbed did not return exactly one query vector.")
    vector = vectors[0]
    return vector.tolist() if hasattr(vector, "tolist") else list(vector)


def search(
    client: QdrantClient,
    collection: str,
    model: TextEmbedding,
    query: str,
    limit: int,
) -> list[dict[str, Any]]:
    points = client.query_points(
        collection_name=collection,
        query=query_vector(model, query),
        limit=limit,
        with_payload=True,
    ).points
    results: list[dict[str, Any]] = []
    for point in points:
        payload = dict(point.payload or {})
        results.append(
            {
                "id": str(payload.get("id", point.id)),
                "source": str(payload.get("source", "")),
                "clause": str(payload.get("clause", "")),
                "score": float(point.score),
                "payload": payload,
            }
        )
    return results


class LocalDenseRetriever:
    """FastEmbed and persistent local Qdrant adapter used by the baseline."""

    def __init__(self, root: Path, config_path: Path) -> None:
        config = load_config(config_path)
        self.collection = str(config["qdrant_collection"])
        self.model = TextEmbedding(
            model_name=str(config["embedding_model"]),
            cache_dir=str(root / str(config["embedding_cache_path"])),
        )
        self.client = open_local_client(root / str(config["qdrant_local_path"]))
        if not self.client.collection_exists(self.collection):
            self.client.close()
            raise FileNotFoundError(
                f"Local Qdrant collection is missing: {self.collection}"
            )

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        """Return the top-k dense results as shared chunk models."""

        hits = search(self.client, self.collection, self.model, query, top_k)
        chunks: list[Chunk] = []
        for hit in hits:
            payload = hit["payload"]
            chunks.append(
                Chunk(
                    id=str(hit["id"]),
                    source=str(hit["source"]),
                    law=str(payload.get("law") or ""),
                    law_title=str(payload.get("law_title") or ""),
                    clause=str(hit["clause"]),
                    section_title=str(payload.get("section_title") or ""),
                    status=str(payload.get("status") or ""),
                    text=str(payload.get("text") or ""),
                    context=str(payload.get("context") or ""),
                    priority=int(payload.get("priority", 100)),
                    supersedes=[str(item) for item in payload.get("supersedes", [])],
                    score=float(hit["score"]),
                    found_by=["dense"],
                )
            )
        return chunks

    def close(self) -> None:
        """Close the local Qdrant client."""

        self.client.close()
