"""Task 8: try the whole agent on photos from the held-out test split.

In plain words: evaluate.py gave the *classifier* its exam. This script gives
the *whole agent* one: photo in, report out. It checks every step on the way:
was the animal right, were the fact cards about that animal, is the report
complete, did the flowchart take the correct turns, and how long did it take?

Three groups of runs, reported separately:

    sample   40 test photos, 4 per animal, drawn at random with seed 42. These
             give the headline numbers.
    hard     known classifier mistakes from results/test_mistakes.csv: for each
             animal the mistake the model was most sure of and the one it was
             least sure of. Picked *because* they are wrong, so they show what
             happens when things go wrong and say nothing about how often.
    no_cards / one_card
             one confident sample photo per predicted animal, searched in a
             temporary knowledge base with none, or only one, of that animal's
             six cards. The full knowledge base has cards for every animal, so
             missing evidence has to be created on purpose.

Nothing is tuned on these results: the model, the 0.84 threshold and the
search settings were fixed before, on training and validation data.

    python src/evaluate_agent.py     # ~15 s on a CPU; LangSmith stays off

Needs models/best_model.pt and chroma_db/. Writes results/agent_eval.csv (one
row per run), results/agent_eval.json (totals), results/agent_eval.md (tables)
and reports in results/sample_reports/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from config import (
    CLASSES,
    CONFIDENCE_THRESHOLD,
    DATA_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SAMPLE_REPORTS_DIR,
    SEED,
    TOP_K,
    set_seed,
)

PER_CLASS = 4  # 4 x 10 animals = 40 photos (the assignment asks for at least 30)
IMAGES_DIR = DATA_DIR / "agent_eval_images"
CSV_PATH = RESULTS_DIR / "agent_eval.csv"
JSON_PATH = RESULTS_DIR / "agent_eval.json"
MD_PATH = RESULTS_DIR / "agent_eval.md"

SHORT_PATH = ["classify_image", "check_prediction", "generate_report", "finish"]
FACTS_PATH = [
    "classify_image",
    "check_prediction",
    "retrieve_information",
    "check_evidence",
    "generate_report",
    "finish",
]
RETRY_PATH = FACTS_PATH[:4] + FACTS_PATH[2:]
REPORT_PARTS = (
    "## Animal identification",
    "- Predicted animal:",
    "- Classification confidence:",
    "## Retrieved animal information",
    "## Evidence",
    "## System information",
    "- Classification status:",
    "- Retrieval status:",
    "- Warnings:",
)


# --- Choosing photos ------------------------------------------------------------


def pick_hard_rows(mistakes) -> list[int]:
    """For each true animal, its most and its least confident known mistake."""
    rows = []
    for name in CLASSES:
        own = mistakes[mistakes["true"] == name].sort_values(
            ["confidence", "index"], ascending=[False, True]
        )
        if len(own):
            rows += [int(own.iloc[0]["index"]), int(own.iloc[-1]["index"])]
    return list(dict.fromkeys(rows))


def export_photos(rows, dataset, out_dir: Path = IMAGES_DIR) -> dict[int, Path]:
    """Copy photos out of the dataset with their original bytes. Returns row -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for row in rows:
        paths[row] = out_dir / f"test_row{row}.jpg"
        paths[row].write_bytes(dataset[row]["image"]["bytes"])
    return paths


# --- Checks (pure functions, unit tested) ---------------------------------------


def expected_path(confidence: float, cards: int, threshold: float = CONFIDENCE_THRESHOLD):
    """The path and status the flowchart should give, worked out from the outside.

    ``cards`` is how many cards the knowledge base holds about the predicted
    animal. Apart from the classifier's confidence, nothing from the agent's run is
    used, so a wrong turn cannot hide.
    """
    from agent import MIN_EVIDENCE_DOCS, NO_EVIDENCE, SUCCESS, UNCERTAIN

    if confidence < threshold:
        return SHORT_PATH, UNCERTAIN
    if cards >= MIN_EVIDENCE_DOCS:
        return FACTS_PATH, SUCCESS
    return RETRY_PATH, NO_EVIDENCE


def report_problems(state: dict, kb_texts: dict[str, str]) -> list[str]:
    """What is missing or wrong in a report (an empty list means complete).

    ``kb_texts`` maps every record ID to its card text in the original file.
    With facts: each of the five sections holds only exact card texts, each
    about the predicted animal, on that section's topic and followed by the
    reference number of its own row in the Evidence table. Without facts: the
    information section holds only the one-line reason.
    """
    from agent import REPORT_SECTIONS, SUCCESS, section_for

    report = state["report"]
    problems = [f"missing part: {part}" for part in REPORT_PARTS if part not in report]
    if f"- Predicted animal: **{state['predicted_class']}**" not in report:
        problems.append("wrong predicted animal")
    if f"- Classification confidence: {state['confidence']:.1%} " not in report:
        problems.append("wrong confidence")
    if not report.partition("- Warnings:")[2].strip():
        problems.append("no warning")
    info = report.partition("## Retrieved animal information")[2].partition("\n## ")[0].strip()

    if state["status"] != SUCCESS:
        if not re.fullmatch(r"_[^_\n]+_", info):
            problems.append("the information section holds more than the reason for no facts")
        if any(text in report for text in kb_texts.values()):
            problems.append("facts given without a reliable prediction and evidence")
        if "_No knowledge-base passages were used._" not in report:
            problems.append("does not say that no passages were used")
        return problems

    # What each section must say, worked out from the evidence and the original cards.
    expected = {section: [] for section, _, _ in REPORT_SECTIONS}
    for n, doc in enumerate(state.get("evidence_docs", []), start=1):
        record = doc["record_id"]
        if doc["animal_label"] != state["predicted_class"]:
            problems.append(f"{record} is about another animal")
        expected[section_for(doc["topic"])].append(f"{kb_texts.get(record, '?')} [{n}]")
        if f"| [{n}] | {record} |" not in report:
            problems.append(f"{record}: no row [{n}] in the Evidence table")
    for section, facts in expected.items():
        body = info.partition(f"### {section}\n")[2].partition("\n### ")[0].strip()
        if not facts:
            problems.append(f"empty section: {section}")
        elif body != "\n".join(facts):
            problems.append(f"{section}: text is not exactly its cards with their references")
    return problems


def check_run(state: dict, true_label: str, cards: int, kb_texts: dict, threshold: float) -> dict:
    """One row of results: what happened and whether each step was right."""
    path, status = expected_path(state["confidence"], cards, threshold)
    docs = state.get("evidence_docs", [])
    predicted = state["predicted_class"]
    problems = report_problems(state, kb_texts)
    return {
        "true": true_label,
        "predicted": predicted,
        "confidence": round(state["confidence"], 4),
        "correct": predicted == true_label,
        "status": state["status"],
        "path_ok": state["steps"] == path and state["status"] == status,
        "steps": len(state["steps"]),
        "searches": state.get("retrieval_attempts", 0),
        "cards_used": len(docs),
        "cards_about_prediction": sum(d["animal_label"] == predicted for d in docs),
        "cards_about_photo": sum(d["animal_label"] == true_label for d in docs),
        "max_distance": round(max((d["distance"] for d in docs), default=0.0), 3) or None,
        "report_complete": not problems,
        "problems": "; ".join(problems + state.get("errors", [])),
        "records": " ".join(d["record_id"] for d in docs),
    }


def summarize(rows: list[dict]) -> dict:
    """Totals for one group of runs."""
    seconds = [r["seconds"] for r in rows]
    success = [r for r in rows if r["status"] == "success"]
    cards = sum(r["cards_used"] for r in rows)

    def count(key, among=rows):
        return sum(bool(r[key]) for r in among)

    return {
        "photos": len(rows),
        "animals": len({r["true"] for r in rows}),
        "correct": count("correct"),
        "statuses": {
            s: sum(r["status"] == s for r in rows)
            for s in ("success", "uncertain", "no_evidence", "error")
        },
        "full_reports_right_animal": count("correct", success),
        "full_reports_wrong_animal": len(success) - count("correct", success),
        "uncertain_but_right": sum(r["status"] == "uncertain" and r["correct"] for r in rows),
        "uncertain_and_wrong": sum(r["status"] == "uncertain" and not r["correct"] for r in rows),
        "path_ok": count("path_ok"),
        "report_complete": count("report_complete"),
        "cards_used": cards,
        "cards_about_prediction": sum(r["cards_about_prediction"] for r in rows),
        "cards_about_photo": sum(r["cards_about_photo"] for r in rows),
        "seconds": {
            "mean": round(statistics.mean(seconds), 3),
            "median": round(statistics.median(seconds), 3),
            "max": round(max(seconds), 3),
            "classifier_mean": round(statistics.mean(r["classifier_s"] for r in rows), 3),
            "search_mean_when_used": round(
                statistics.mean([r["search_s"] for r in rows if r["searches"]] or [0]), 3
            ),
        },
    }


# --- Running --------------------------------------------------------------------


class TimedAgent:
    """The compiled agent, with a stopwatch around the classifier and the search."""

    def __init__(self, classify_fn, search_fn, threshold=CONFIDENCE_THRESHOLD, top_k=TOP_K):
        import agent

        self.spent = {"classifier_s": 0.0, "search_s": 0.0}
        self.app = agent.build_graph(
            self._timed(classify_fn, "classifier_s"),
            self._timed(search_fn, "search_s"),
            threshold=threshold,
            top_k=top_k,
        )

    def _timed(self, fn, key):
        def wrapper(*args):
            start = time.perf_counter()
            try:
                return fn(*args)
            finally:
                self.spent[key] += time.perf_counter() - start

        return wrapper

    def run(self, image_path) -> tuple[dict, dict]:
        import agent

        self.spent.update(classifier_s=0.0, search_s=0.0)
        start = time.perf_counter()
        state = agent.run_agent(image_path, self.app)
        seconds = time.perf_counter() - start
        return state, {"seconds": seconds, **self.spent}


def search_in(collection):
    import retrieve

    return lambda q, k, label: retrieve.search(q, k, label, collection=collection)


class CardRemover:
    """Takes an animal's cards out of a (temporary) collection and puts them back."""

    def __init__(self, collection, label: str, keep: int):
        self.collection, self.label, self.keep = collection, label, keep

    def __enter__(self):
        cards = self.collection.get(
            where={"animal_label": self.label}, include=["documents", "metadatas", "embeddings"]
        )
        order = sorted(range(len(cards["ids"])), key=lambda i: cards["ids"][i])[self.keep :]
        self.removed = {
            key: [cards[key][i] for i in order]
            for key in ("ids", "documents", "metadatas", "embeddings")
        }
        self.collection.delete(ids=self.removed["ids"])
        return self

    def __exit__(self, *exc):
        self.collection.add(**self.removed)


def run_group(group, rows, label_of, photos, timed, cards_of, kb_texts) -> list[tuple[dict, dict]]:
    """Run the agent on each photo. Returns (result row, final state) pairs."""
    out = []
    for row in rows:
        state, times = timed.run(photos[row].relative_to(ROOT_DIR).as_posix())
        if state["predicted_class"] is None:  # a photo that cannot be read is a real failure
            raise RuntimeError(f"row {row}: {state['errors']}")
        checked = check_run(
            state,
            label_of[row],
            cards_of(state["predicted_class"]),
            kb_texts,
            CONFIDENCE_THRESHOLD,
        )
        checked = {"group": group, "row": row, **checked}
        checked.update({key: round(value, 4) for key, value in times.items()})
        out.append((checked, state))
    return out


# --- Writing results ------------------------------------------------------------


def results_markdown(rows: list[dict], summary: dict) -> str:
    def share(part, whole):
        return f"{part} of {whole}" + (f" ({part / whole:.1%})" if whole else "")

    names = [g for g in ("sample", "hard", "no_cards", "one_card") if g in summary["groups"]]
    groups = [summary["groups"][g] for g in names]
    table = [
        ("Photos (animals)", lambda g: f"{g['photos']} ({g['animals']})"),
        ("Animal right", lambda g: share(g["correct"], g["photos"])),
        ("Full reports, right animal", lambda g: str(g["full_reports_right_animal"])),
        ("Full reports, **wrong** animal", lambda g: str(g["full_reports_wrong_animal"])),
        ("Uncertain, guess was wrong", lambda g: str(g["uncertain_and_wrong"])),
        ("Uncertain, guess was right", lambda g: str(g["uncertain_but_right"])),
        ("No-evidence reports", lambda g: str(g["statuses"]["no_evidence"])),
        ("Cards about the predicted animal", lambda g: share(*_cards(g, "cards_about_prediction"))),
        ("Cards about the animal in the photo", lambda g: share(*_cards(g, "cards_about_photo"))),
        ("Correct path through the graph", lambda g: share(g["path_ok"], g["photos"])),
        ("Complete reports", lambda g: share(g["report_complete"], g["photos"])),
        (
            "Seconds per photo: mean / median / max",
            lambda g: " / ".join(f"{g['seconds'][k]:.2f}" for k in ("mean", "median", "max")),
        ),
    ]
    lines = [
        "# End-to-end evaluation of the agent (Task 8)",
        "",
        f"Written by `python src/evaluate_agent.py` on {summary['date']}. Seed {summary['seed']}, "
        f"confidence threshold {summary['threshold']}, top-k {summary['top_k']}, "
        f"{summary['hardware']}, LangSmith off. The discussion is in `agent_eval_analysis.md`.",
        "",
        "Only the `sample` group (random test photos) says how good the agent is. `hard` holds "
        "known classifier mistakes; `no_cards` and `one_card` repeat confident sample photos "
        "with the predicted animal's cards taken out of a temporary knowledge base. Cards kept = "
        "cards that passed the evidence check; a no-evidence report prints none of them.",
        "",
        "| Check | " + " | ".join(names) + " |",
        "| --- |" + " --- |" * len(names),
        *[f"| {title} | " + " | ".join(fn(g) for g in groups) + " |" for title, fn in table],
        "",
        f"First photo after starting the program: {summary['cold_start_seconds']:.1f} s, because "
        "the model and the sentence embedder are loaded then. The times above are for photos "
        "after that.",
        "",
    ]
    for name in names:
        lines += [
            f"## {name}",
            "",
            "| Row | True | Predicted | Confidence | Status | Cards kept | Path ok | Complete "
            "| Seconds |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            if r["group"] == name:
                guess = r["predicted"] if r["correct"] else f"**{r['predicted']}** (wrong)"
                lines.append(
                    f"| {r['row']} | {r['true']} | {guess} | {r['confidence']:.1%} | "
                    f"{r['status']} | {r['cards_used']} | {'yes' if r['path_ok'] else 'NO'} | "
                    f"{'yes' if r['report_complete'] else 'NO'} | {r['seconds']:.2f} |"
                )
        lines.append("")
    return "\n".join(lines)


def _cards(group: dict, key: str) -> tuple[int, int]:
    return group[key], group["cards_used"]


def save_reports(results, out_dir: Path = SAMPLE_REPORTS_DIR) -> list[str]:
    """Reports to read: the first sample photo of each animal, and every hard photo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("sample_*.md"), *out_dir.glob("hard_*.md")]:
        old.unlink()  # written by an earlier run of this script
    names, seen = [], set()
    for checked, state in results:
        group = checked["group"]
        if group not in ("sample", "hard") or (group == "sample" and checked["true"] in seen):
            continue
        if group == "sample":
            seen.add(checked["true"])
        name = f"{group}_{checked['true'].lower()}_row{checked['row']}.md"
        (out_dir / name).write_text(state["report"], encoding="utf-8")
        names.append(name)
    return names


def hardware() -> str:
    import platform

    import torch

    return (
        f"{os.cpu_count()}-core CPU, Python {platform.python_version()}, "
        f"PyTorch {torch.__version__}"
    )


# --- Main -----------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=PER_CLASS, help="test photos per animal")
    args = parser.parse_args(argv)

    # No traces: they would add network time and send test photos' results away.
    os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.chdir(ROOT_DIR)  # photo paths in the reports are relative to the repo
    set_seed(SEED)

    import pandas as pd
    from datasets import Image

    import agent
    import build_vector_db
    from data import load_dataset_split, load_split
    from evaluate import MISTAKES_PATH, sample_test_rows
    from train import log_experiment

    started = datetime.now(UTC)
    split = load_split()
    label_of = dict(zip(split["index"], split["label"], strict=True))
    sample = [r for rows in sample_test_rows(split, args.per_class).values() for r in rows]
    mistakes = pd.read_csv(MISTAKES_PATH)
    hard = pick_hard_rows(mistakes)
    dataset = load_dataset_split().cast_column("image", Image(decode=False))
    photos = export_photos(dict.fromkeys(sample + hard), dataset)
    records = build_vector_db.load_records()
    kb_texts = {r["record_id"]: r["text"] for r in records}

    def all_cards(label):
        return sum(r["animal_label"] == label for r in records)

    timed = TimedAgent(agent.default_classify, agent.default_search)
    _, cold = timed.run(photos[sample[0]].relative_to(ROOT_DIR).as_posix())  # loads the models
    results = []
    for group, rows in (("sample", sample), ("hard", hard)):
        results += run_group(group, rows, label_of, photos, timed, all_cards, kb_texts)

    # One confident sample photo per predicted animal, with that animal's cards removed.
    confident = {}
    for checked, _ in results:
        if checked["group"] == "sample" and checked["status"] == agent.SUCCESS:
            confident.setdefault(checked["predicted"], checked["row"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="kb_", dir=DATA_DIR))
    try:
        copy = build_vector_db.build(persist_dir=temp_dir, collection_name="agent_eval")
        timed_copy = TimedAgent(agent.default_classify, search_in(copy))
        for group, keep in (("no_cards", 0), ("one_card", 1)):
            for label in CLASSES:
                if label in confident:
                    with CardRemover(copy, label, keep):
                        results += run_group(
                            group,
                            [confident[label]],
                            label_of,
                            photos,
                            timed_copy,
                            lambda name, label=label, keep=keep: (
                                keep if name == label else all_cards(name)
                            ),
                            kb_texts,
                        )
    finally:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()  # lets Windows delete the folder
        shutil.rmtree(temp_dir, ignore_errors=True)

    rows = [checked for checked, _ in results]
    groups = list(dict.fromkeys(r["group"] for r in rows))
    summary = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "task": "evaluate_agent",
        "date": started.strftime("%Y-%m-%d"),
        "seed": SEED,
        "per_class": args.per_class,
        "threshold": CONFIDENCE_THRESHOLD,
        "top_k": TOP_K,
        "hardware": hardware(),
        "cold_start_seconds": round(cold["seconds"], 2),
        "groups": {g: summarize([r for r in rows if r["group"] == g]) for g in groups},
    }
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)
    JSON_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(results_markdown(rows, summary), encoding="utf-8")
    log_experiment(summary)
    saved = save_reports(results)

    # The agent must give the same wrong answers evaluate.py wrote down.
    known = dict(zip(mistakes["index"], mistakes["predicted"], strict=True))
    differs = [r["row"] for r in rows if r["group"] == "hard" and r["predicted"] != known[r["row"]]]
    for name, g in summary["groups"].items():
        print(
            f"{name:9s} {g['correct']}/{g['photos']} right, {g['statuses']}, "
            f"path ok {g['path_ok']}, complete {g['report_complete']}, "
            f"mean {g['seconds']['mean']} s"
        )
    print(f"{len(saved)} reports saved; tables in {MD_PATH.relative_to(ROOT_DIR).as_posix()}")
    if differs:
        print(f"WARNING: other guesses than in test_mistakes.csv for rows {differs}")
    ok = all(r["path_ok"] and r["report_complete"] for r in rows) and not differs
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
