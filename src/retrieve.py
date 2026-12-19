"""Task 3: semantic search over the ChromaDB collection.

In plain words: the question is turned into 384 numbers with the same sentence
model that embedded the fact cards, and ChromaDB hands back the k cards whose
numbers are closest. "Distance" is how far apart the meanings are: 0 means the
same meaning, bigger means less alike (cosine distance, from 0 to 2).
"Similarity" is ``1 - distance``, so higher is better.

    from retrieve import retrieve
    retrieve("Elephant", top_k=3)                       # a predicted label
    retrieve("Which animal spins silk webs?", top_k=5)  # or any question

For a predicted label, the question asks for the facts a report needs
(identification, habitat, diet, behaviour, life cycle, ecological role), and
by default only that animal's cards are searched (a metadata filter). The
filter means a cat photo can never get dog facts by accident; if the
collection has no cards for the label, the result is empty, which the agent
treats as missing evidence. A free-text question searches every card.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

from config import CHROMA_COLLECTION, CHROMA_DIR, CLASSES, EMBEDDING_MODEL, TOP_K

SOURCE_SEPARATOR = " | "  # same as build_vector_db.SOURCE_SEPARATOR (checked by a test)

QUERY_TOPICS = (
    "identification and physical characteristics",
    "habitat and distribution",
    "diet and feeding",
    "behavior",
    "life cycle and reproduction",
    "ecological role and interesting facts",
)


def build_query(animal_label: str) -> str:
    """The search question for a predicted label, e.g. for the Elephant class."""
    return f"{animal_label}: " + ", ".join(QUERY_TOPICS) + "."


@lru_cache(maxsize=4)
def _cached_collection(persist_dir: str, name: str, expected_model: str | None):
    from build_vector_db import get_client

    client = get_client(Path(persist_dir))
    if name not in [c.name for c in client.list_collections()]:
        raise FileNotFoundError(
            f"no ChromaDB collection {name!r} in {persist_dir}. "
            "Build it first with `python src/build_vector_db.py`."
        )
    # No embedding function is passed: ChromaDB re-creates the one saved with
    # the collection, so questions are embedded exactly like the cards were.
    collection = client.get_collection(name)
    stored_model = (collection.metadata or {}).get("embedding_model")
    if expected_model and stored_model != expected_model:
        raise ValueError(
            f"collection {name!r} was built with {stored_model!r}, but EMBEDDING_MODEL is "
            f"{expected_model!r}. Rebuild it with `python src/build_vector_db.py`."
        )
    return collection


def get_collection(
    persist_dir: Path = CHROMA_DIR,
    name: str = CHROMA_COLLECTION,
    expected_model: str | None = EMBEDDING_MODEL,
):
    """Open the saved collection (no rebuilding); it is opened once and reused.

    ``build_vector_db.build`` clears this cache, so a rebuild in the same
    process is picked up.
    """
    return _cached_collection(str(persist_dir), name, expected_model)


def search(
    query: str,
    top_k: int = TOP_K,
    animal_label: str | None = None,
    collection=None,
) -> list[dict]:
    """Return up to ``top_k`` passages, closest first, with ids, metadata and distances."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    collection = collection if collection is not None else get_collection()
    where = {"animal_label": animal_label} if animal_label else None
    result = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    passages = []
    for record_id, text, meta, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        strict=True,
    ):
        passages.append(
            {
                "record_id": record_id,
                "animal_label": meta["animal_label"],
                "topic": meta["topic"],
                "text": text,
                "sources": [s for s in meta.get("sources", "").split(SOURCE_SEPARATOR) if s],
                "source_document": meta.get("source_document", ""),
                "distance": float(distance),
                "similarity": 1.0 - float(distance),
            }
        )
    return passages


def _as_class(text: str) -> str | None:
    """The class name if ``text`` is one, ignoring case and spaces ("elephant" -> "Elephant")."""
    by_lower = {c.lower(): c for c in CLASSES}
    return by_lower.get(text.strip().lower())


def retrieve(
    label_or_query: str,
    top_k: int = TOP_K,
    collection=None,
    filter_by_label: bool = True,
) -> list[dict]:
    """Search with a predicted class name or with any question.

    A class name (one of ``config.CLASSES``, any letter case) becomes :func:`build_query` and,
    with ``filter_by_label``, only that animal's passages are searched.
    Anything else is used as the question as it is, over all passages.
    """
    label = _as_class(label_or_query)
    if label:
        return search(
            build_query(label),
            top_k=top_k,
            animal_label=label if filter_by_label else None,
            collection=collection,
        )
    return search(label_or_query, top_k=top_k, collection=collection)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search the animal knowledge base.")
    parser.add_argument("query", help="a class name such as Elephant, or any question")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args(argv)
    for p in retrieve(args.query, top_k=args.top_k):
        print(f"{p['record_id']}  {p['topic']:<38} distance {p['distance']:.3f}")


if __name__ == "__main__":
    main()
