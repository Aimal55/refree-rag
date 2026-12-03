from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from referee_rag.retrieval.local_dense import (  # noqa: E402
    embedding_input,
    load_config,
    local_qdrant_path,
    open_local_client,
    read_jsonl,
    replace_collection,
    selected_chunks,
)

CHUNKS_PATH = ROOT / "data" / "processed" / "chunks" / "all_custom.jsonl"
MANIFEST_PATH = ROOT / "data" / "processed" / "index_manifest.json"
CONFIG_PATH = ROOT / "configs" / "ingestion.yaml"


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def current_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Index default-enabled chunks into local Qdrant.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing collection before recreating and indexing it.",
    )
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="Leave the shared processed index manifest unchanged.",
    )
    args = parser.parse_args()
    index_started = time.perf_counter()
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunk file is missing: {CHUNKS_PATH}")
    config = load_config(CONFIG_PATH)
    chunks = selected_chunks(read_jsonl(CHUNKS_PATH))
    for field in ("source", "status"):
        counts = Counter(str(chunk.get(field, "<missing>")) for chunk in chunks)
        print(f"indexed_{field}_counts={dict(sorted(counts.items()))}")
    cache_path = ROOT / str(config["embedding_cache_path"])
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_before = directory_size(cache_path)

    model_started = time.perf_counter()
    model = TextEmbedding(
        model_name=str(config["embedding_model"]),
        cache_dir=str(cache_path),
    )

    inputs = [embedding_input(chunk) for chunk in chunks]
    embedding_started = time.perf_counter()
    vectors = list(model.embed(inputs, batch_size=64))
    embedding_elapsed = time.perf_counter() - embedding_started
    model_elapsed = time.perf_counter() - model_started
    cache_added = max(0, directory_size(cache_path) - cache_before)
    print(
        f"model_load_and_embed_setup_seconds={model_elapsed:.2f} "
        f"cache_bytes_added={cache_added} "
        f"cache_mib_added={cache_added / (1024 * 1024):.2f}"
    )
    client_path = local_qdrant_path(ROOT, str(config["qdrant_local_path"]))
    write_started = time.perf_counter()
    client = open_local_client(client_path)
    try:
        collection = str(config["qdrant_collection"])
        if client.collection_exists(collection):
            if not args.reset:
                raise RuntimeError(
                    f"Collection already exists: {collection}. Pass --reset to replace it."
                )
            client.delete_collection(collection)
            if client.collection_exists(collection):
                raise RuntimeError(f"Failed to reset Qdrant collection: {collection}")
            print(f"collection_reset={collection}")
        dimension = replace_collection(
            client,
            collection,
            chunks,
            vectors,
        )
        indexed_count = client.count(collection, exact=True).count
        if indexed_count != len(chunks):
            raise RuntimeError(
                f"Expected {len(chunks)} indexed points, found {indexed_count}."
            )
    finally:
        client.close()
    qdrant_write_elapsed = time.perf_counter() - write_started

    manifest = {
        "strategy": str(config["chunking_strategy"]),
        "chunking_version": str(config["chunking_version"]),
        "embedding_model": str(config["embedding_model"]),
        "dimension": dimension,
        "chunk_count": indexed_count,
        "date": datetime.now(UTC).isoformat(),
        "git_commit": current_commit(),
    }
    if not args.skip_manifest:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(f"collection={config['qdrant_collection']}")
    print(f"qdrant_path={client_path}")
    print(f"indexed_count={indexed_count}")
    print(f"embedding_dimension={dimension}")
    print(f"embedding_seconds={embedding_elapsed:.2f}")
    print(f"qdrant_write_seconds={qdrant_write_elapsed:.2f}")
    print(f"index_total_seconds={time.perf_counter() - index_started:.2f}")
    print(f"index_manifest={'unchanged' if args.skip_manifest else MANIFEST_PATH}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
