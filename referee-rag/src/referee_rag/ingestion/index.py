"""Index chunk text and metadata into a dense Qdrant collection."""

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, NamedVector, VectorParams

from ..schemas import Chunk


def ensure_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    """Create a collection that reserves dense and future sparse vector names."""

    if client.collection_exists(name):
        return
    client.create_collection(
        collection_name=name,
        vectors={"dense": VectorParams(size=vector_size, distance=Distance.COSINE)},
    )


def index_chunks(chunks: list[Chunk], embeddings: object, url: str, collection: str) -> int:
    """Embed chunks and write full metadata payloads to Qdrant."""

    if not chunks:
        return 0
    probe = embeddings.embed_query(chunks[0].text)
    client = QdrantClient(url=url)
    ensure_collection(client, collection, len(probe))
    store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=embeddings,
        vector_name="dense",
    )
    documents = []
    for chunk in chunks:
        from langchain_core.documents import Document
        documents.append(Document(page_content=chunk.text, metadata=chunk.model_dump()))
    store.add_documents(documents)
    return len(documents)
