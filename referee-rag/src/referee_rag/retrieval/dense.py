"""Dense sentence-embedding retrieval against Qdrant."""

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ..schemas import Chunk
from .filters import (
    MetadataValue,
    apply_metadata_filters,
    fetch_linked_candidates,
    inject_supersedes_chunks,
)


class DenseRetriever:
    """Embed a query and search the dense named vector in Qdrant."""

    def __init__(
        self,
        embeddings: object,
        url: str,
        collection: str,
        source_priority: bool = False,
    ) -> None:
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.source_priority = source_priority
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=collection,
            embedding=embeddings,
        )

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> list[Chunk]:
        """Return dense top-k plus linked context, preserving dense result order."""

        _, context = self.retrieve_with_context(query, top_k, filters)
        return context

    def retrieve_top_k(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> list[Chunk]:
        """Retrieve exactly the dense-score top-k."""

        results = self.store.similarity_search_with_score(
            query,
            k=top_k,
            filter=apply_metadata_filters(filters),
        )
        chunks: list[Chunk] = []
        for document, score in results:
            payload = document.metadata
            chunks.append(Chunk(
                id=str(payload.get("id", document.id or "")),
                source=str(payload.get("source", "")),
                law=str(payload.get("law", "")),
                law_title=str(payload.get("law_title", "")),
                clause=str(payload.get("clause", "")),
                section_title=str(payload.get("section_title", "")),
                text=document.page_content,
                context=str(payload.get("context", "")),
                priority=int(payload.get("priority", 100)),
                supersedes=list(payload.get("supersedes", [])),
                score=float(score),
                found_by=["dense"],
            ))
        return chunks

    def retrieve_with_context(
        self,
        query: str,
        top_k: int,
        filters: dict[str, MetadataValue] | None = None,
    ) -> tuple[list[Chunk], list[Chunk]]:
        """Return ordinary dense top-k and its optional supersedes-expanded context."""

        top_chunks = self.retrieve_top_k(query, top_k, filters)
        if not self.source_priority:
            return top_chunks, top_chunks
        candidates = fetch_linked_candidates(self.client, self.collection, top_chunks)
        return top_chunks, inject_supersedes_chunks(top_chunks, candidates)
