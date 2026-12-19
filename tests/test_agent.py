"""Checks for the LangGraph agent (Tasks 4 and 5), with a stand-in classifier and search.

No model, no ChromaDB and no LangSmith: ``classify_fn`` returns made-up
probabilities and ``search_fn`` returns made-up passages, so every route of the
flowchart can be forced and checked quickly.
"""

import json

import pytest
from langgraph.errors import GraphRecursionError

import agent
import calibrate_threshold as ct
import config
import main as main_cli
from config import CLASSES


def probs_for(label, confidence):
    """10 probabilities that add up to 1, with ``label`` on top at ``confidence``."""
    rest = (1.0 - confidence) / (len(CLASSES) - 1)
    return {c: (confidence if c == label else rest) for c in CLASSES}


def stub_classifier(label="Elephant", confidence=0.97):
    return lambda image_path: probs_for(label, confidence)


def doc(record_id, label="Elephant", distance=0.3, topic="Habitat and distribution"):
    return {
        "record_id": record_id,
        "animal_label": label,
        "topic": topic,
        "text": f"{label} fact from {record_id}.",
        "sources": ["Source A"],
        "distance": distance,
    }


class StubSearch:
    """Records every call; answers with ``first`` on the first call, then ``later``."""

    def __init__(self, first, later=None):
        self.first, self.later, self.calls = first, later if later is not None else first, []

    def __call__(self, query, top_k, animal_label):
        self.calls.append((query, top_k, animal_label))
        return list(self.first if len(self.calls) == 1 else self.later)


TOPICS = (
    "Identification",
    "Habitat and distribution",
    "Diet and feeding",
    "Behavior and communication",
    "Life cycle and reproduction",
    "Ecological role and interesting facts",
)
# five cards, one per topic except the last, so every report section has one
GOOD_DOCS = [doc(f"KB-06-0{i}", distance=0.2 + 0.05 * i, topic=TOPICS[i - 1]) for i in range(1, 6)]


def run(classify_fn, search_fn, threshold=0.84):
    app = agent.build_graph(classify_fn=classify_fn, search_fn=search_fn, threshold=threshold)
    return agent.run_agent("photo.jpg", app)


# --- the four ways through the flowchart --------------------------------------


def test_confident_with_evidence_goes_the_full_way_and_succeeds():
    search = StubSearch(GOOD_DOCS)
    state = run(stub_classifier("Elephant", 0.97), search)
    assert state["steps"] == [
        "classify_image",
        "check_prediction",
        "retrieve_information",
        "check_evidence",
        "generate_report",
        "finish",
    ]
    assert state["status"] == agent.SUCCESS
    assert state["predicted_class"] == "Elephant" and state["confidence"] == pytest.approx(0.97)
    assert state["evidence_ok"] and state["retrieval_attempts"] == 1
    # the search asked for the predicted animal only, with top-k from config
    assert search.calls == [(search.calls[0][0], config.TOP_K, "Elephant")]
    assert search.calls[0][0].startswith("Elephant:")
    for d in GOOD_DOCS:
        assert d["record_id"] in state["report"]


def test_low_confidence_skips_the_search_and_reports_uncertain():
    search = StubSearch(GOOD_DOCS)
    state = run(stub_classifier("Cat", 0.55), search)
    assert state["steps"] == ["classify_image", "check_prediction", "generate_report", "finish"]
    assert state["status"] == agent.UNCERTAIN
    assert search.calls == []  # no facts are fetched for a guess we don't trust
    assert "uncertain" in state["report"].lower() and "KB-" not in state["report"]
    assert "Cat" in state["report"]


def test_missing_evidence_retries_once_then_reports_no_evidence():
    search = StubSearch([])
    state = run(stub_classifier(), search)
    assert state["steps"] == [
        "classify_image",
        "check_prediction",
        "retrieve_information",
        "check_evidence",
        "retrieve_information",
        "check_evidence",
        "generate_report",
        "finish",
    ]
    assert state["status"] == agent.NO_EVIDENCE
    assert state["retrieval_attempts"] == agent.MAX_RETRIEVAL_ATTEMPTS == 2
    assert "not enough evidence" in state["report"].lower() and "KB-" not in state["report"]
    # fallback = one short query per report topic, over all cards (no label filter)
    fallback = search.calls[1:]
    assert len(fallback) == len(agent_topics())
    assert all(q.startswith("Elephant:") and label is None for q, _, label in fallback)


def test_fallback_search_can_rescue_the_report():
    search = StubSearch([], later=[doc("KB-06-01"), doc("KB-06-02", topic="Diet")])
    state = run(stub_classifier(), search)
    assert state["status"] == agent.SUCCESS
    assert state["retrieval_attempts"] == 2
    assert [d["record_id"] for d in state["evidence_docs"]] == ["KB-06-01", "KB-06-02"]


def test_fallback_keeps_good_passages_from_the_first_try():
    # one fitting card on each try: together they are enough
    search = StubSearch([doc("KB-06-01")], later=[doc("KB-06-01"), doc("KB-06-02")])
    state = run(stub_classifier(), search)
    assert state["status"] == agent.SUCCESS
    assert [d["record_id"] for d in state["evidence_docs"]] == ["KB-06-01", "KB-06-02"]


def test_fallback_never_lets_another_animal_into_the_report():
    search = StubSearch([], later=[doc("KB-05-01", label="Dog"), doc("KB-05-02", label="Dog")])
    state = run(stub_classifier("Elephant", 0.97), search)
    assert state["status"] == agent.NO_EVIDENCE
    assert "KB-05" not in state["report"]


def test_unreadable_image_gives_an_error_report_without_searching():
    def broken(image_path):
        raise OSError("cannot identify image file")

    search = StubSearch(GOOD_DOCS)
    state = run(broken, search)
    assert state["status"] == agent.ERROR
    assert state["steps"] == ["classify_image", "check_prediction", "generate_report", "finish"]
    assert search.calls == []
    assert "cannot identify image file" in state["report"]
    assert state["errors"] and state["errors"][0].startswith("classify_image")


def test_search_crash_is_caught_and_ends_as_no_evidence():
    def crash(query, top_k, animal_label):
        raise FileNotFoundError("no ChromaDB collection")

    state = run(stub_classifier(), crash)
    assert state["status"] == agent.NO_EVIDENCE
    assert len(state["errors"]) == 2  # both attempts failed and said so
    assert "no ChromaDB collection" in state["report"]


# --- the two decisions in detail ------------------------------------------------


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [(0.8399, agent.UNCERTAIN), (0.84, agent.SUCCESS), (0.99, agent.SUCCESS)],
)
def test_threshold_boundary(confidence, expected):
    assert run(stub_classifier("Elephant", confidence), StubSearch(GOOD_DOCS))["status"] == expected


def test_far_away_or_wrong_animal_passages_do_not_count_as_evidence():
    docs = [
        doc("KB-06-01", distance=0.2),
        doc("KB-06-02", distance=0.9),  # too far
        doc("KB-05-01", label="Dog", distance=0.1),  # another animal
    ]
    state = run(stub_classifier(), StubSearch(docs))
    assert state["status"] == agent.NO_EVIDENCE  # only one fitting passage, two needed
    assert "1 fitting passages" in state["evidence_reason"]


@pytest.mark.parametrize(
    ("state", "route"),
    [
        ({"prediction_check": "confident"}, "confident"),
        ({"prediction_check": "uncertain"}, "uncertain"),
        ({"prediction_check": "error"}, "error"),
        ({}, "error"),
    ],
)
def test_route_after_prediction(state, route):
    assert agent.route_after_prediction(state) == route


@pytest.mark.parametrize(
    ("state", "route"),
    [
        ({"evidence_ok": True, "retrieval_attempts": 1}, "enough"),
        ({"evidence_ok": False, "retrieval_attempts": 1}, "retry"),
        ({"evidence_ok": False, "retrieval_attempts": 2}, "give_up"),
        ({"evidence_ok": False, "retrieval_attempts": 9}, "give_up"),
    ],
)
def test_route_after_evidence(state, route):
    assert agent.route_after_evidence(state) == route


# --- bounded --------------------------------------------------------------------


def test_the_flow_is_bounded():
    longest = run(stub_classifier(), StubSearch([]))  # the retry path is the longest
    assert len(longest["steps"]) == 8 < agent.RECURSION_LIMIT
    # and the step cap is real: a too-small cap stops the run with an error
    app = agent.build_graph(classify_fn=stub_classifier(), search_fn=StubSearch([]))
    with pytest.raises(GraphRecursionError):
        app.invoke({"image_path": "x", "errors": [], "steps": []}, config={"recursion_limit": 4})


def test_every_route_points_to_a_real_node():
    nodes = set(agent.build_graph(stub_classifier(), StubSearch([])).get_graph().nodes)
    for decisions in agent.ROUTES.values():
        assert set(decisions.values()) <= nodes


# --- export ---------------------------------------------------------------------


def test_export_writes_mermaid_with_every_node_and_decision(tmp_path, monkeypatch):
    from langchain_core.runnables import graph_mermaid

    def offline(*args, **kwargs):
        raise ConnectionError("no internet in CI")

    monkeypatch.setattr(graph_mermaid, "draw_mermaid_png", offline)
    written = agent.export_graph(png_path=tmp_path / "g.png", mmd_path=tmp_path / "g.mmd")
    assert written == [tmp_path / "g.mmd"]
    text = (tmp_path / "g.mmd").read_text()
    for node in (
        "classify_image",
        "check_prediction",
        "retrieve_information",
        "check_evidence",
        "generate_report",
        "finish",
    ):
        assert node in text
    assert "uncertain / error" in text and "enough / give_up" in text and "retry" in text


def test_committed_mermaid_file_matches_the_graph(tmp_path, monkeypatch):
    from langchain_core.runnables import graph_mermaid

    monkeypatch.setattr(graph_mermaid, "draw_mermaid_png", lambda *a, **k: b"")
    agent.export_graph(png_path=tmp_path / "g.png", mmd_path=tmp_path / "g.mmd")
    assert (tmp_path / "g.mmd").read_text() == agent.GRAPH_MMD_PATH.read_text(), (
        "graph changed: run `python src/agent.py --export` and commit results/"
    )
    assert agent.GRAPH_PNG_PATH.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- command line -----------------------------------------------------------------


def test_main_prints_and_saves_the_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(agent, "default_classify", stub_classifier("Elephant", 0.95))
    monkeypatch.setattr(agent, "default_search", StubSearch(GOOD_DOCS))
    out = tmp_path / "report.md"
    assert main_cli.main(["photo.jpg", "--save", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "status: success" in printed and "Elephant" in out.read_text()


def test_main_json_and_error_exit_code(monkeypatch, capsys):
    def broken(image_path):
        raise FileNotFoundError("no such photo")

    monkeypatch.setattr(agent, "default_classify", broken)
    assert main_cli.main(["missing.jpg", "--json"]) == 1
    state = json.loads(capsys.readouterr().out)
    assert state["status"] == "error" and state["steps"][-1] == "finish"


# --- confidence threshold (chosen on validation) ----------------------------------


def test_threshold_table_on_a_hand_worked_example():
    confidences = [0.99, 0.95, 0.70, 0.60, 0.40]
    correct = [True, True, False, True, False]
    row = {r["threshold"]: r for r in ct.threshold_table(confidences, correct, [0.5, 0.8])}
    assert row[0.5]["mistakes_caught"] == 1 and row[0.5]["right_flagged"] == 0
    assert row[0.8]["mistakes_caught"] == 2 and row[0.8]["right_flagged"] == 1
    assert row[0.8]["flagged_share"] == pytest.approx(3 / 5)
    assert row[0.8]["accuracy_when_confident"] == pytest.approx(1.0)
    assert row[0.8]["youden_j"] == pytest.approx(1.0 - 1 / 3)


def test_pick_threshold_respects_the_flag_cap_and_prefers_the_lower_line():
    table = [
        {"threshold": 0.5, "flagged_share": 0.02, "youden_j": 0.4},
        {"threshold": 0.6, "flagged_share": 0.04, "youden_j": 0.4},
        {"threshold": 0.7, "flagged_share": 0.20, "youden_j": 0.9},
    ]
    assert ct.pick_threshold(table, max_flagged=0.05)["threshold"] == 0.5
    with pytest.raises(ValueError):
        ct.pick_threshold(table, max_flagged=0.01)


def test_config_threshold_is_the_one_picked_on_validation():
    saved = json.loads(ct.THRESHOLD_PATH.read_text())
    assert saved["split"] == "val"
    assert saved["chosen"]["threshold"] == config.CONFIDENCE_THRESHOLD
    # re-picking from the saved validation predictions gives the same line
    assert ct.summarise(ct.load_predictions())["chosen"] == saved["chosen"]


def test_threshold_script_reads_only_validation_rows(monkeypatch):
    """Run predict_validation on a fake split and record which rows it touches."""
    import types

    import pandas as pd

    import data
    import evaluate
    import model as model_lib
    import train

    names = ["train"] * 7 + ["val"] * 2 + ["test"] * 1
    split = pd.DataFrame(
        {
            "index": range(20),
            "label": [CLASSES[i % 10] for i in range(20)],
            "split": [names[i % 10] for i in range(20)],
        }
    )
    touched = {}

    class RecordingSubset:
        def __init__(self, hf_dataset, rows, labels, transform):
            touched["rows"] = list(rows)
            self.rows = list(rows)

        def __len__(self):
            return len(self.rows)

    def fake_predict_loader(model, loader):
        n = len(loader.dataset)
        return {"y_true": [0] * n, "y_pred": [0] * n, "confidences": [0.9] * n}

    monkeypatch.setattr(data, "load_split", lambda *a, **k: split)
    monkeypatch.setattr(data, "load_dataset_split", lambda: None)
    monkeypatch.setattr(train, "AnimalsSubset", RecordingSubset)
    monkeypatch.setattr(evaluate, "predict_loader", fake_predict_loader)
    monkeypatch.setattr(
        model_lib, "load_checkpoint", lambda p: (types.SimpleNamespace(), {"image_size": 224})
    )
    monkeypatch.setattr(ct, "set_seed", lambda seed: None)
    rows = ct.predict_validation()
    val_rows = set(split.loc[split["split"] == "val", "index"])
    assert set(touched["rows"]) == val_rows == {r["index"] for r in rows}


def agent_topics():
    from retrieve import QUERY_TOPICS

    return QUERY_TOPICS
