"""Task 3: semantic search over the ChromaDB collection."""


def build_query(animal_label: str) -> str:
    raise NotImplementedError


def retrieve(animal_label: str, top_k: int = 5) -> list[dict]:
    """Return passages with record ids, metadata and distances/scores."""
    raise NotImplementedError
