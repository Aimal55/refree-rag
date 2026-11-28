"""Dense sentence-embedding retrieval against Qdrant."""

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from ..schemas import Chunk


class DenseRetriever:
    """Embed a query and search the dense named vector in Qdrant."""

    def __init__(self, embeddings: object, url: str, collection: str) -> None:
        self.client = QdrantClient(url=url)
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=collection,
            embedding=embeddings,
        )

    def retrieve(self, query: str, top_k: int, filters: dict | None = None) -> list[Chunk]:
        """Retrieve chunks and convert LangChain documents to shared schemas."""

        results = self.store.similarity_search_with_score(query, k=top_k)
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
