"""Ingestion CLI: download, parse, chunk, and index source documents."""

import argparse
from pathlib import Path

import yaml
from sentence_transformers import SentenceTransformer

from referee_rag.ingestion.chunk import chunk_markdown
from referee_rag.ingestion.download import download_source
from referee_rag.ingestion.parse import parse_pdf
from referee_rag.ingestion.index import index_chunks
from referee_rag.settings import settings


def main() -> None:
    """Run selected ingestion stages from the source registry."""

    parser = argparse.ArgumentParser(description="Ingest Laws documents")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--parse", action="store_true")
    parser.add_argument("--chunk", action="store_true")
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    registry_path = Path("data_sources.yaml")
    data = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or []
    all_stages = not any((args.download, args.parse, args.chunk, args.index))
    embeddings = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    for source in data:
        raw_path = Path(source["file"])
        if args.download or all_stages:
            download_source(source["url"], raw_path)
        markdown = ""
        if args.parse or all_stages:
            output = Path("data/processed") / f"{source['id']}.md"
            markdown = parse_pdf(raw_path, output)
        elif args.chunk or args.index:
            markdown_path = Path("data/processed") / f"{source['id']}.md"
            markdown = markdown_path.read_text(encoding="utf-8") if markdown_path.exists() else ""
        if args.chunk or args.index or all_stages:
            chunks = chunk_markdown(markdown, source=source["id"])
            if args.index or all_stages:
                print(f"{source['id']}: indexed {index_chunks(chunks, embeddings, settings.qdrant_url, settings.qdrant_collection)} chunks")


if __name__ == "__main__":
    main()
