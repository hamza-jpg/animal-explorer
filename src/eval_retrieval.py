"""Task 3: compare top-k = 3 and top-k = 5 on the real ChromaDB collection.

In plain words: we ask the knowledge base questions whose right answer we
already know, and count how often the right card comes back, and how many of
the returned cards are about the right animal. We do it once fetching 3 cards
and once fetching 5, to see what the extra 2 cards buy.

Two kinds of questions:

1. **Label queries** (what the agent sends): the 10 class names, each turned
   into ``retrieve.build_query``. Checked twice: with the animal filter (what
   the agent uses) we count how many of the 6 topics are covered; without the
   filter we count how many cards are about the right animal (label
   precision), which shows how well the embeddings alone separate animals.
2. **Hand-written questions**: 20 questions (2 per animal) that do not name
   the animal, each with the one card that answers it. We report hit rate
   (the right card is in the top k), MRR (1 / rank of the right card, 0 if
   missing) and label precision.

    python src/eval_retrieval.py   # writes results/retrieval_eval.json and .md
"""

from __future__ import annotations

import json
import time
from collections import Counter

from config import CLASSES, RESULTS_DIR

TOPK_VALUES = (3, 5)
TOPICS_PER_ANIMAL = 6

# (question, record_id of the card that answers it). The animal is not named.
QUESTIONS = (
    ("Which insect has wings covered in tiny scales and antennae with enlarged tips?", "KB-01-01"),
    ("Which animal goes through egg, caterpillar, chrysalis and adult stages?", "KB-01-05"),
    ("Which obligate carnivore needs nutrients from animal-based food?", "KB-02-03"),
    ("Which pet has retractable claws, whiskers and excellent balance?", "KB-02-01"),
    ("Which bird forms a pecking order and takes dust baths?", "KB-03-04"),
    ("How many days does an embryo develop in the egg before hatching?", "KB-03-05"),
    ("Which ruminant has a four-compartment stomach for digesting grass?", "KB-04-03"),
    ("Which farm animal gives birth to a calf after about nine months?", "KB-04-05"),
    ("Which animal related to wolves is used for search-and-rescue and detection?", "KB-05-06"),
    ("Which pet communicates by barking, whining and tail movement?", "KB-05-04"),
    ("Which animal has a trunk used to smell, drink and grab objects?", "KB-06-01"),
    ("Which mammal has a pregnancy of about 22 months?", "KB-06-05"),
    ("Which hindgut fermenter digests fiber in the cecum and colon?", "KB-07-03"),
    ("What are a mare, a stallion and a foal?", "KB-07-05"),
    ("Which animal is raised for wool that can be spun into textiles?", "KB-08-06"),
    ("Which animal lives in flocks and communicates with bleats?", "KB-08-04"),
    ("Which arachnid with eight legs is not an insect?", "KB-09-01"),
    ("What is silk used for besides catching prey in webs?", "KB-09-04"),
    ("Which rodent buries nuts and forgets some, helping trees grow?", "KB-10-06"),
    ("Which animal glides between trees using skin membranes?", "KB-10-04"),
)


def label_of(record_id: str) -> str:
    """KB-06-03 -> Elephant (the middle number is the animal, 01 to 10)."""
    return CLASSES[int(record_id.split("-")[1]) - 1]


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


TOPIC_BY_CARD = {
    "01": "Identification",
    "02": "Habitat and distribution",
    "03": "Diet and feeding",
    "04": "Behavior",
    "05": "Life cycle and reproduction",
    "06": "Ecological role and interesting facts",
}


def topics_of(label: str) -> dict:
    """record_id -> topic for one animal's six cards (KB-AA-TT numbering)."""
    animal = f"{CLASSES.index(label) + 1:02d}"
    return {f"KB-{animal}-{card}": topic for card, topic in TOPIC_BY_CARD.items()}


def score_label_queries(search_fn, top_k: int) -> dict:
    """``search_fn(label_or_query, top_k, filter_by_label)`` -> passages."""
    filtered, unfiltered = [], []
    for label in CLASSES:
        hits = search_fn(label, top_k, True)
        filtered.append(
            {
                "label": label,
                "record_ids": [p["record_id"] for p in hits],
                "topic_coverage": len({p["topic"] for p in hits}) / TOPICS_PER_ANIMAL,
                "mean_distance": mean(p["distance"] for p in hits),
            }
        )
        hits = search_fn(label, top_k, False)
        unfiltered.append(
            {
                "label": label,
                "record_ids": [p["record_id"] for p in hits],
                "label_precision": mean(p["animal_label"] == label for p in hits),
                "mean_distance": mean(p["distance"] for p in hits),
            }
        )
    left_out = Counter()
    for label, row in zip(CLASSES, filtered, strict=True):
        got = set(row["record_ids"])
        left_out.update(t for rid, t in topics_of(label).items() if rid not in got)
    return {
        "filtered": {
            # Each animal has 6 cards with 6 different topics, so a filtered
            # top-k always covers k of 6: this follows from the data. Which
            # topics are left out is the measured part.
            "mean_topic_coverage": mean(r["topic_coverage"] for r in filtered),
            "topics_left_out": dict(left_out.most_common()),
            "mean_distance": mean(r["mean_distance"] for r in filtered),
            "per_label": filtered,
        },
        "unfiltered": {
            "mean_label_precision": mean(r["label_precision"] for r in unfiltered),
            "mean_distance": mean(r["mean_distance"] for r in unfiltered),
            "per_label": unfiltered,
        },
    }


def score_questions(search_fn, top_k: int, questions=QUESTIONS) -> dict:
    rows = []
    for question, expected in questions:
        hits = search_fn(question, top_k, False)
        ids = [p["record_id"] for p in hits]
        rank = ids.index(expected) + 1 if expected in ids else None
        rows.append(
            {
                "question": question,
                "expected": expected,
                "record_ids": ids,
                "rank": rank,
                "label_precision": mean(p["animal_label"] == label_of(expected) for p in hits),
            }
        )
    return {
        "hit_rate": mean(r["rank"] is not None for r in rows),
        "mrr": mean(1 / r["rank"] if r["rank"] else 0.0 for r in rows),
        "mean_label_precision": mean(r["label_precision"] for r in rows),
        "misses": [r["question"] for r in rows if r["rank"] is None],
        "per_question": rows,
    }


def evaluate(search_fn, topk_values=TOPK_VALUES) -> dict:
    results = {}
    for k in topk_values:
        start = time.perf_counter()
        results[str(k)] = {
            "label_queries": score_label_queries(search_fn, k),
            "questions": score_questions(search_fn, k),
        }
        results[str(k)]["seconds"] = round(time.perf_counter() - start, 3)
    return results


def to_markdown(results: dict) -> str:
    lines = [
        "| Metric | " + " | ".join(f"top-k = {k}" for k in results) + " |",
        "| --- |" + " --- |" * len(results),
    ]
    rows = [
        (
            "Label query, filtered: topics covered (of 6, = k by design)",
            lambda r: r["label_queries"]["filtered"]["mean_topic_coverage"] * 6,
        ),
        (
            "Label query, unfiltered: right-animal passages",
            lambda r: r["label_queries"]["unfiltered"]["mean_label_precision"],
        ),
        ("Questions: right card in top k (hit rate)", lambda r: r["questions"]["hit_rate"]),
        ("Questions: MRR", lambda r: r["questions"]["mrr"]),
        (
            "Questions: right-animal passages",
            lambda r: r["questions"]["mean_label_precision"],
        ),
    ]
    for name, fn in rows:
        lines.append(f"| {name} | " + " | ".join(f"{fn(r):.3f}" for r in results.values()) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from retrieve import get_collection, retrieve

    collection = get_collection()

    def search_fn(query, top_k, filter_by_label):
        return retrieve(query, top_k, collection=collection, filter_by_label=filter_by_label)

    results = evaluate(search_fn)
    payload = {
        "date": time.strftime("%Y-%m-%d"),
        "collection_size": collection.count(),
        "embedding_model": collection.metadata.get("embedding_model"),
        "distance": collection.metadata.get("hnsw:space"),
        "results": results,
    }
    (RESULTS_DIR / "retrieval_eval.json").write_text(json.dumps(payload, indent=2) + "\n")
    table = to_markdown(results)
    (RESULTS_DIR / "retrieval_eval.md").write_text(table)
    print(table)
    for k, r in results.items():
        print(f"top-k {k} missed: {r['questions']['misses']}")
        print(f"top-k {k} topics left out: {r['label_queries']['filtered']['topics_left_out']}")


if __name__ == "__main__":
    main()
