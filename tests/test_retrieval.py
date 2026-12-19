"""Checks for the knowledge base, ChromaDB index and search (Task 3).

These use a real ChromaDB saved in a temporary folder, but a tiny stand-in
embedding (hashed word counts) instead of all-MiniLM-L6-v2, so CI needs no
model download and the results are exact. Cards that share words get close
vectors, which is enough to test that search, filters and metadata work.
"""

import hashlib
import json
import math

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

import build_vector_db
import config
import eval_retrieval
import retrieve

DIM = 256


class HashedWordsEmbedding(EmbeddingFunction):
    """Bag of words hashed into 256 slots, scaled to length 1."""

    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * DIM
            for word in text.lower().replace(".", " ").replace(",", " ").split():
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    @staticmethod
    def name() -> str:
        return "hashed-words-test"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "HashedWordsEmbedding":
        return HashedWordsEmbedding()


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    persist_dir = tmp_path_factory.mktemp("chroma")
    built = build_vector_db.build(
        persist_dir=persist_dir,
        collection_name="test_kb",
        embedding_function=HashedWordsEmbedding(),
    )
    return built, persist_dir


def write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def good_record(**changes):
    record = {
        "record_id": "KB-02-01",
        "animal_label": "Cat",
        "topic": "Identification",
        "text": "Cat. A small carnivorous mammal.",
        "sources": ["Source A", "Source B"],
        "source_document": "Animal Explorer Knowledge Base v1.0",
    }
    record.update(changes)
    return record


# --- loading the knowledge base ----------------------------------------------


def test_only_the_jsonl_file_is_the_ingestion_source():
    assert config.KB_PATH.name == "animal_explorer_knowledge_base.jsonl"
    source = (config.ROOT_DIR / "src" / "build_vector_db.py").read_text()
    assert '.txt"' not in source and '.pdf"' not in source


def test_real_kb_has_60_cards_six_per_class_with_unique_ids():
    records = build_vector_db.load_records()
    assert len(records) == 60
    for label in config.CLASSES:
        cards = [r for r in records if r["animal_label"] == label]
        assert len(cards) == 6
    assert len({r["record_id"] for r in records}) == 60


@pytest.mark.parametrize(
    "bad, message",
    [
        (good_record(animal_label="Zebra"), "not a classifier class"),
        (good_record(text=""), "missing"),
        (good_record(sources=[]), "missing"),
    ],
)
def test_bad_records_are_rejected(tmp_path, bad, message):
    with pytest.raises(ValueError, match=message):
        build_vector_db.load_records(write_jsonl(tmp_path / "kb.jsonl", [bad]))


def test_duplicate_record_ids_are_rejected(tmp_path):
    path = write_jsonl(tmp_path / "kb.jsonl", [good_record(), good_record()])
    with pytest.raises(ValueError, match="repeats record_id"):
        build_vector_db.load_records(path)


def test_metadata_is_flat_and_keeps_sources():
    meta = build_vector_db.record_metadata(good_record())
    assert meta["record_id"] == "KB-02-01"
    assert meta["animal_label"] == "Cat"
    assert meta["topic"] == "Identification"
    assert meta["sources"] == "Source A | Source B"
    assert meta["sources"].split(build_vector_db.SOURCE_SEPARATOR) == ["Source A", "Source B"]
    assert all(isinstance(v, str) for v in meta.values())


# --- the ChromaDB collection --------------------------------------------------


def test_collection_is_saved_and_reopens_without_rebuilding(collection):
    _, persist_dir = collection
    reopened = build_vector_db.get_client(persist_dir).get_collection(
        "test_kb", embedding_function=HashedWordsEmbedding()
    )
    assert reopened.count() == 60
    assert reopened.metadata["hnsw:space"] == "cosine"
    assert reopened.metadata["source_file"] == "animal_explorer_knowledge_base.jsonl"
    stored = reopened.get(ids=["KB-06-01"], include=["metadatas", "documents"])
    meta = stored["metadatas"][0]
    assert meta["animal_label"] == "Elephant"
    assert meta["topic"] == "Identification"
    assert meta["sources"]
    assert stored["documents"][0].startswith("Elephant.")


def test_rebuilding_replaces_instead_of_duplicating(tmp_path):
    for _ in range(2):
        built = build_vector_db.build(
            persist_dir=tmp_path, collection_name="twice", embedding_function=HashedWordsEmbedding()
        )
    assert built.count() == 60


def test_missing_collection_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_vector_db.py"):
        retrieve.get_collection(tmp_path, "nothing_here")


# --- search -------------------------------------------------------------------


def test_build_query_names_the_animal_and_the_report_topics():
    query = retrieve.build_query("Elephant")
    assert query.startswith("Elephant:")
    for word in ("habitat", "diet", "behavior", "life cycle", "physical"):
        assert word in query


@pytest.mark.parametrize("top_k", [3, 5])
def test_label_search_returns_k_cards_of_that_animal_closest_first(collection, top_k):
    built, _ = collection
    hits = retrieve.retrieve("Spider", top_k=top_k, collection=built)
    assert len(hits) == top_k
    assert {h["animal_label"] for h in hits} == {"Spider"}
    distances = [h["distance"] for h in hits]
    assert distances == sorted(distances)
    for h in hits:
        assert h["record_id"].startswith("KB-09-")
        assert h["sources"] and isinstance(h["sources"], list)
        assert h["similarity"] == pytest.approx(1 - h["distance"])
        assert h["text"] and h["topic"]


def test_free_text_question_searches_every_animal(collection):
    built, _ = collection
    hits = retrieve.retrieve(
        "trunk used to smell touch drink and manipulate objects", top_k=3, collection=built
    )
    assert hits[0]["record_id"] == "KB-06-01"


def test_unfiltered_label_search_can_return_other_animals(collection):
    built, _ = collection
    hits = retrieve.retrieve("Cow", top_k=10, collection=built, filter_by_label=False)
    assert len(hits) == 10  # not limited to the 6 cow cards


def test_label_with_no_cards_returns_nothing(tmp_path):
    built = build_vector_db.build(
        persist_dir=tmp_path, collection_name="no_dogs", embedding_function=HashedWordsEmbedding()
    )
    built.delete(where={"animal_label": "Dog"})
    assert retrieve.retrieve("Dog", top_k=5, collection=built) == []


def test_top_k_above_the_animal_card_count_returns_all_six(collection):
    built, _ = collection
    hits = retrieve.retrieve("Horse", top_k=10, collection=built)
    assert len(hits) == 6
    assert {h["record_id"] for h in hits} == {f"KB-07-0{i}" for i in range(1, 7)}


def test_class_names_are_matched_in_any_letter_case(collection):
    built, _ = collection
    hits = retrieve.retrieve(" elephant ", top_k=3, collection=built)
    assert {h["animal_label"] for h in hits} == {"Elephant"}


def test_get_collection_reopens_the_saved_collection_from_disk(tmp_path):
    build_vector_db.build(
        persist_dir=tmp_path, collection_name="reopen", embedding_function=HashedWordsEmbedding()
    )
    # ChromaDB rebuilds the saved embedding function itself; none is passed in.
    reopened = retrieve.get_collection(tmp_path, "reopen", expected_model=None)
    assert reopened.count() == 60
    assert retrieve.retrieve("Sheep", top_k=3, collection=reopened)[0]["animal_label"] == "Sheep"


def test_get_collection_refuses_a_collection_built_with_another_model(tmp_path):
    build_vector_db.build(
        persist_dir=tmp_path, collection_name="other", embedding_function=HashedWordsEmbedding()
    )
    with pytest.raises(ValueError, match="Rebuild"):
        retrieve.get_collection(tmp_path, "other", expected_model=config.EMBEDDING_MODEL)


def test_rebuilding_clears_the_cached_collection(tmp_path):
    build_vector_db.build(
        persist_dir=tmp_path, collection_name="cache", embedding_function=HashedWordsEmbedding()
    )
    first = retrieve.get_collection(tmp_path, "cache", expected_model=None)
    build_vector_db.build(
        persist_dir=tmp_path, collection_name="cache", embedding_function=HashedWordsEmbedding()
    )
    second = retrieve.get_collection(tmp_path, "cache", expected_model=None)
    assert second is not first
    assert second.count() == 60


def test_sources_separator_is_the_same_in_both_modules():
    assert retrieve.SOURCE_SEPARATOR == build_vector_db.SOURCE_SEPARATOR


def test_top_k_must_be_positive(collection):
    built, _ = collection
    with pytest.raises(ValueError):
        retrieve.search("anything", top_k=0, collection=built)


# --- top-k comparison metrics ---------------------------------------------------


def fake_hit(record_id, distance=0.1):
    return {
        "record_id": record_id,
        "animal_label": eval_retrieval.label_of(record_id),
        "topic": record_id,  # one topic per card, enough for coverage counting
        "distance": distance,
    }


def test_label_of_reads_the_animal_number():
    assert eval_retrieval.label_of("KB-01-03") == "Butterfly"
    assert eval_retrieval.label_of("KB-10-06") == "Squirrel"


def test_question_scores_match_a_hand_worked_example():
    answers = {
        "q1": ["KB-06-01", "KB-06-02", "KB-07-01"],  # right card first: 1/1
        "q2": ["KB-09-02", "KB-09-04", "KB-01-01"],  # right card second: 1/2
        "q3": ["KB-02-01", "KB-05-01", "KB-02-02"],  # missing: 0
    }
    questions = [("q1", "KB-06-01"), ("q2", "KB-09-04"), ("q3", "KB-05-03")]

    def search_fn(query, top_k, filter_by_label):
        return [fake_hit(i) for i in answers[query][:top_k]]

    scores = eval_retrieval.score_questions(search_fn, 3, questions)
    assert scores["hit_rate"] == pytest.approx(2 / 3)
    assert scores["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    # right-animal shares: q1 2/3, q2 2/3, q3 1/3 (only KB-05-01 is a dog)
    assert scores["mean_label_precision"] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3) / 3)
    assert scores["misses"] == ["q3"]


def test_comparison_runs_for_both_k_on_the_real_collection(collection):
    built, _ = collection

    def search_fn(query, top_k, filter_by_label):
        return retrieve.retrieve(query, top_k, collection=built, filter_by_label=filter_by_label)

    results = eval_retrieval.evaluate(search_fn)
    assert set(results) == {"3", "5"}
    k3, k5 = results["3"], results["5"]
    # one card per topic per animal, so a filtered top-k covers exactly k of 6
    assert k3["label_queries"]["filtered"]["mean_topic_coverage"] == pytest.approx(3 / 6)
    assert k5["label_queries"]["filtered"]["mean_topic_coverage"] == pytest.approx(5 / 6)
    assert sum(k5["label_queries"]["filtered"]["topics_left_out"].values()) == 10
    # a bigger k can only find more right cards, never fewer
    assert k5["questions"]["hit_rate"] >= k3["questions"]["hit_rate"]
    assert "top-k = 3" in eval_retrieval.to_markdown(results)
