"""Tests for the end-to-end evaluation: does the checker notice when something is wrong?"""

import pandas as pd
import pytest

import agent
import build_vector_db
import config
import data
import evaluate
import evaluate_agent as ea

RECORDS = build_vector_db.load_records()
KB_TEXTS = {r["record_id"]: r["text"] for r in RECORDS}


def fake_search(available):
    """A stand-in search over the real cards; every card is equally close (0.3)."""

    def search(query, top_k, label):
        docs = [r for r in available if label in (None, r["animal_label"])]
        return [{**r, "distance": 0.3} for r in docs[:top_k]]

    return search


def run(label="Cat", confidence=0.99, available=RECORDS):
    app = agent.build_graph(lambda _: {label: confidence}, fake_search(available))
    return agent.run_agent("photo.jpg", app)


def check(state, true_label="Cat", cards=6):
    return ea.check_run(state, true_label, cards, KB_TEXTS, config.CONFIDENCE_THRESHOLD)


# --- choosing photos ----------------------------------------------------------


def test_sample_is_seeded_balanced_and_from_the_test_split():
    split = data.load_split()
    sample = evaluate.sample_test_rows(split, ea.PER_CLASS)
    rows = [r for part in sample.values() for r in part]
    assert len(set(rows)) == ea.PER_CLASS * 10 >= 30
    by_row = split.set_index("index")
    assert (by_row.loc[rows, "split"] == "test").all()
    for name, part in sample.items():
        assert len(part) == ea.PER_CLASS and (by_row.loc[part, "label"] == name).all()
    assert sample == evaluate.sample_test_rows(split, ea.PER_CLASS)
    assert sample != evaluate.sample_test_rows(split, ea.PER_CLASS, seed=1)


def test_sample_cannot_be_a_hidden_second_full_evaluation():
    with pytest.raises(ValueError, match="tenth"):
        evaluate.sample_test_rows(data.load_split(), 36)  # 360 of 3,534


def test_hard_rows_are_the_surest_and_least_sure_mistake_of_each_animal():
    mistakes = pd.DataFrame(
        [(1, "Cat", 0.5), (2, "Cat", 0.99), (3, "Cat", 0.7), (4, "Dog", 0.6)],
        columns=["index", "true", "confidence"],
    )
    assert ea.pick_hard_rows(mistakes) == [2, 1, 4]  # one Dog mistake is not repeated


# --- expected paths -------------------------------------------------------------


@pytest.mark.parametrize(
    ("confidence", "keep", "status", "steps"),
    [(0.99, 6, "success", 6), (0.84, 2, "success", 6), (0.5, 6, "uncertain", 4)]
    + [(0.99, 1, "no_evidence", 8), (0.99, 0, "no_evidence", 8)],
)
def test_expected_path_matches_what_the_agent_does(confidence, keep, status, steps):
    cat = [r for r in RECORDS if r["animal_label"] == "Cat"][:keep]
    others = [r for r in RECORDS if r["animal_label"] != "Cat"]
    state = run(confidence=confidence, available=cat + others)
    path, expected_status = ea.expected_path(confidence, keep)
    assert state["steps"] == path and len(path) == steps
    assert state["status"] == expected_status == status
    assert check(state, cards=keep)["path_ok"]


def test_a_wrong_turn_is_noticed():
    state = run(confidence=0.99)
    assert not check({**state, "confidence": 0.5})["path_ok"]  # should have been uncertain
    assert not check({**state, "steps": state["steps"][:-1]})["path_ok"]


# --- report checks ----------------------------------------------------------------


@pytest.mark.parametrize("confidence", [0.99, 0.5])
def test_real_reports_pass(confidence):
    assert ea.report_problems(run(confidence=confidence), KB_TEXTS) == []


def test_broken_reports_are_noticed():
    state = run()
    record = state["evidence_docs"][0]["record_id"]
    text = KB_TEXTS[record]
    broken = {
        "not exactly its cards": state["report"].replace(text, text + " Cats can fly."),
        "Habitat: text": state["report"].replace("### Habitat\n", "### Habitat\n\nCats fly."),
        "Diet: text": state["report"]
        .replace("### Habitat", "### X")
        .replace("### Diet", "### Habitat")
        .replace("### X", "### Diet"),
        "wrong predicted animal": state["report"].replace("**Cat**", "**Dog**"),
        "wrong confidence": state["report"].replace("confidence: 99.0%", "confidence: 12.0%"),
        "no warning": state["report"].partition("- Warnings:")[0] + "- Warnings:\n",
        "Evidence table": state["report"].replace(f"| [1] | {record} |", "| [1] | KB-99-99 |"),
        "missing part": state["report"].replace("## System information", ""),
    }
    for problem, report in broken.items():
        assert report != state["report"]
        assert problem in " ".join(ea.report_problems({**state, "report": report}, KB_TEXTS))


def test_an_empty_section_is_noticed():
    cats = [r for r in RECORDS if r["animal_label"] == "Cat"]
    state = run(available=[r for r in cats if "Habitat" not in r["topic"]])
    assert ea.report_problems(state, KB_TEXTS) == ["empty section: Habitat"]


def test_facts_in_an_uncertain_report_are_noticed():
    state = run(confidence=0.5)
    leaky = {**state, "report": state["report"] + KB_TEXTS["KB-02-01"]}
    assert "facts given" in " ".join(ea.report_problems(leaky, KB_TEXTS))
    made_up = state["report"].replace("\n## Evidence", "Cats can fly.\n\n## Evidence")
    problems = ea.report_problems({**state, "report": made_up}, KB_TEXTS)
    assert "more than the reason" in " ".join(problems)


# --- totals -------------------------------------------------------------------------


def test_a_confident_mistake_counts_as_a_full_report_about_the_wrong_animal():
    times = {"seconds": 0.2, "classifier_s": 0.1, "search_s": 0.05}
    rows = [
        {"group": "sample", "row": n, **check(state, true), **times}
        for n, (state, true) in enumerate(
            [(run(), "Cat"), (run(), "Dog"), (run(confidence=0.5), "Dog")]
        )
    ]
    total = ea.summarize(rows)
    assert (total["photos"], total["correct"]) == (3, 1)
    assert (total["full_reports_right_animal"], total["full_reports_wrong_animal"]) == (1, 1)
    assert (total["uncertain_and_wrong"], total["uncertain_but_right"]) == (1, 0)
    assert total["cards_about_prediction"] == total["cards_used"] == 2 * total["cards_about_photo"]
    assert total["path_ok"] == total["report_complete"] == 3
    assert total["seconds"]["mean"] == pytest.approx(0.2)


def test_removed_cards_are_put_back(tmp_path):
    from test_retrieval import HashedWordsEmbedding

    kb = build_vector_db.build(persist_dir=tmp_path, embedding_function=HashedWordsEmbedding())
    cats = {"where": {"animal_label": "Cat"}}
    before = kb.get(**cats)
    with ea.CardRemover(kb, "Cat", keep=1):
        assert kb.get(**cats)["ids"] == ["KB-02-01"] and kb.count() == 55
    after = kb.get(**cats)
    assert sorted(after["ids"]) == sorted(before["ids"]) and kb.count() == 60
