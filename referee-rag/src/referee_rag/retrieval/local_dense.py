from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    VectorParams,
)

from ..schemas import Chunk
from .filters import (
    MetadataValue,
    apply_metadata_filters,
    chunk_from_payload,
    fetch_linked_candidates,
    inject_supersedes_chunks,
)
from .hybrid import hybrid_retrieve
from .rerank import CrossEncoderReranker, rerank_chunks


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


def local_qdrant_path(root: Path, configured_path: str) -> Path:
    """Resolve the configured local path or the explicit dev override."""

    override = os.environ.get("QDRANT_LOCAL_PATH")
    path = Path(override) if override else Path(configured_path)
    return path if path.is_absolute() else root / path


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
    filters: dict[str, MetadataValue] | None = None,
) -> list[dict[str, Any]]:
    points = client.query_points(
        collection_name=collection,
        query=query_vector(model, query),
        limit=limit,
        with_payload=True,
        query_filter=apply_metadata_filters(filters),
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

    def __init__(
        self,
        root: Path,
        config_path: Path,
        source_priority: bool = False,
        hybrid: bool = False,
        rerank: bool = False,
        reranker_model: str | None = None,
    ) -> None:
        config = load_config(config_path)
        self.collection = str(config["qdrant_collection"])
        self.source_priority = source_priority
        self.hybrid = hybrid
        self.rerank_enabled = rerank
        self.reranker = (
            CrossEncoderReranker(reranker_model)
            if rerank and reranker_model
            else CrossEncoderReranker()
            if rerank
            else None
        )
        self.model = TextEmbedding(
            model_name=str(config["embedding_model"]),
            cache_dir=str(root / str(config["embedding_cache_path"])),
        )
        self.client = open_local_client(
            local_qdrant_path(root, str(config["qdrant_local_path"]))
        )
        self._indexed_chunks_cache: list[Chunk] | None = None
        if not self.client.collection_exists(self.collection):
            self.client.close()
            raise FileNotFoundError(
                f"Local Qdrant collection is missing: {self.collection}"
            )

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> list[Chunk]:
        """Return dense top-k plus linked context when source priority is enabled."""

        _, context = self.retrieve_with_context(query, top_k, filters)
        return context

    def retrieve_top_k(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> list[Chunk]:
        """Return the unmodified dense-score top-k."""

        return self.retrieve_ranked(query, top_k, filters)

    def retrieve_ranked(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> list[Chunk]:
        """Return the ranked top-k after enabled hybrid retrieval and reranking."""

        candidate_limit = max(20, top_k * 4)
        hits = search(
            self.client,
            self.collection,
            self.model,
            query,
            candidate_limit,
            filters,
        )
        dense = [
            chunk_from_payload(hit["payload"], float(hit["score"]), ["dense"])
            for hit in hits
        ]
        ranked = dense
        if self.hybrid:
            sparse = self._sparse_search(query, candidate_limit, filters)
            ranked = hybrid_retrieve(dense, sparse, limit=candidate_limit)
        if self.rerank_enabled:
            ranked = rerank_chunks(
                query,
                ranked,
                limit=top_k,
                reranker=self.reranker,
            )
        return ranked[:top_k]

    def retrieve_with_context(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> tuple[list[Chunk], list[Chunk]]:
        """Return dense top-k and final context, including linked chunks if enabled."""

        top_chunks = self.retrieve_ranked(query, top_k, filters)
        if not self.source_priority:
            return top_chunks, top_chunks
        return top_chunks, self.expand_supersedes(top_chunks)

    def expand_supersedes(self, top_chunks: list[Chunk]) -> list[Chunk]:
        """Append superseding chunks without changing the ranked top-k."""

        candidates = fetch_linked_candidates(self.client, self.collection, top_chunks)
        return inject_supersedes_chunks(top_chunks, candidates)

    def all_indexed_chunks(
        self,
        filters: dict[str, MetadataValue] | None = None,
    ) -> list[Chunk]:
        """Load indexed payloads for local lexical search and reference resolution."""

        if not filters and self._indexed_chunks_cache is not None:
            return self._indexed_chunks_cache
        chunks: list[Chunk] = []
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=apply_metadata_filters(filters),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            chunks.extend(
                chunk_from_payload(dict(record.payload or {}))
                for record in records
            )
            if offset is None:
                break
        if not filters:
            self._indexed_chunks_cache = chunks
        return chunks

    def chunks_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        """Fetch only the requested indexed chunks, preserving requested ID order."""

        if not chunk_ids:
            return []
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[FieldCondition(key="id", match=MatchAny(any=chunk_ids))]
            ),
            limit=len(chunk_ids),
            with_payload=True,
            with_vectors=False,
        )
        by_id: dict[str, Chunk] = {}
        for record in records:
            chunk = chunk_from_payload(dict(record.payload or {}))
            by_id[chunk.id] = chunk
        return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.casefold())

    def _sparse_search(
        self,
        query: str,
        limit: int,
        filters: dict[str, MetadataValue] | None,
    ) -> list[Chunk]:
        chunks = self.all_indexed_chunks(filters)
        query_terms = self._tokens(query)
        if not chunks or not query_terms:
            return []
        documents = [
            self._tokens(f"{chunk.context} {chunk.section_title} {chunk.text}")
            for chunk in chunks
        ]
        document_frequency: Counter[str] = Counter(
            term for terms in documents for term in set(terms)
        )
        average_length = sum(map(len, documents)) / len(documents)
        scores: list[tuple[int, float]] = []
        for index, terms in enumerate(documents):
            term_frequency = Counter(terms)
            score = 0.0
            for term in query_terms:
                frequency = term_frequency[term]
                if frequency == 0:
                    continue
                inverse = math.log(
                    1 + (len(documents) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                denominator = frequency + 1.5 * (
                    1 - 0.75 + 0.75 * len(terms) / max(average_length, 1)
                )
                score += inverse * frequency * 2.5 / denominator
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda result: (-result[1], result[0]))
        return [
            chunks[index].model_copy(
                update={
                    "score": score,
                    "found_by": ["sparse"],
                }
            )
            for index, score in scores[:limit]
        ]

    def close(self) -> None:
        """Close the local Qdrant client."""

        self.client.close()
