"""Task 3: build a persistent ChromaDB collection from the knowledge base.

In plain words: the knowledge base is 60 short fact cards, six per animal. We
turn each card's text into a list of 384 numbers (an "embedding") with the
all-MiniLM-L6-v2 sentence model, so that cards about similar things get
similar numbers. ChromaDB stores the cards, their numbers and their labels
(animal, topic, record ID, sources) in a folder on disk (``chroma_db/``), so
the agent can search them later without building anything again.

Only ``knowledge_base/animal_explorer_knowledge_base.jsonl`` is read. The TXT
and PDF files hold the same cards, and indexing them too would store every
card two or three times.

    python src/build_vector_db.py            # builds chroma_db/ (~20 s on a CPU)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import CHROMA_COLLECTION, CHROMA_DIR, CLASSES, EMBEDDING_MODEL, KB_PATH, SEED

REQUIRED_FIELDS = ("record_id", "animal_label", "topic", "text", "sources", "source_document")
SOURCE_SEPARATOR = " | "  # ChromaDB metadata values must be plain strings or numbers
DISTANCE_SPACE = "cosine"  # distance = 1 - cosine similarity (0 = same meaning)


def load_records(path: Path = KB_PATH) -> list[dict]:
    """Read and check the JSONL records. Raises ``ValueError`` on a bad record."""
    records, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [f for f in REQUIRED_FIELDS if not record.get(f)]
            if missing:
                raise ValueError(f"{path}:{line_no} is missing {missing}")
            if record["animal_label"] not in CLASSES:
                raise ValueError(
                    f"{path}:{line_no} has label {record['animal_label']!r}, "
                    f"which is not a classifier class {CLASSES}"
                )
            if record["record_id"] in seen:
                raise ValueError(f"{path}:{line_no} repeats record_id {record['record_id']}")
            seen.add(record["record_id"])
            records.append(record)
    if not records:
        raise ValueError(f"{path} has no records")
    return records


def record_metadata(record: dict) -> dict:
    """The metadata stored next to a passage (flat strings, as ChromaDB needs)."""
    return {
        "record_id": record["record_id"],
        "animal_label": record["animal_label"],
        "topic": record["topic"],
        "sources": SOURCE_SEPARATOR.join(record["sources"]),
        "source_document": record["source_document"],
        "classification": record.get("classification", ""),
        "scope_note": record.get("scope_note", ""),
    }


def default_embedding_function(model_name: str = EMBEDDING_MODEL):
    """all-MiniLM-L6-v2 through sentence-transformers, run locally on the CPU."""
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(model_name=model_name, device="cpu")


def get_client(persist_dir: Path = CHROMA_DIR):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
    )


def build(
    kb_path: Path = KB_PATH,
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION,
    embedding_function=None,
):
    """(Re)build the collection from scratch and return it.

    An old collection with the same name is deleted first, so running this
    twice gives the same 60 passages, never 120.
    """
    import retrieve  # its cache may hold a handle to the collection we replace

    retrieve._cached_collection.cache_clear()
    records = load_records(kb_path)
    embedding_function = embedding_function or default_embedding_function()
    client = get_client(persist_dir)
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)
    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={
            "hnsw:space": DISTANCE_SPACE,
            "source_file": Path(kb_path).name,
            "embedding_model": getattr(embedding_function, "model_name", "custom"),
            "seed": SEED,  # nothing here is random; recorded for the experiment log
            "kb_version": records[0]["source_document"],
        },
    )
    collection.add(
        ids=[r["record_id"] for r in records],
        documents=[r["text"] for r in records],
        metadatas=[record_metadata(r) for r in records],
    )
    return collection


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kb", type=Path, default=KB_PATH)
    parser.add_argument("--persist-dir", type=Path, default=CHROMA_DIR)
    parser.add_argument("--collection", default=CHROMA_COLLECTION)
    args = parser.parse_args(argv)
    collection = build(args.kb, args.persist_dir, args.collection)
    print(f"stored {collection.count()} passages in {args.persist_dir} ({args.collection})")


if __name__ == "__main__":
    main()
