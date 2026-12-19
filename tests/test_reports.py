"""Checks for the full report (Task 7) and the LangSmith tracing hooks (Task 6).

Stand-in classifier and search, as in test_agent.py; tracing is checked with a
fake LangSmith client that only records what would have been sent, so no key
and no network are needed.
"""

import re
import uuid

import langsmith
import pytest
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith.run_helpers import tracing_context

import agent
from test_agent import GOOD_DOCS, TOPICS, StubSearch, doc, run, stub_classifier

SECTIONS = ["General description", "Habitat", "Diet", "Behavior", "Interesting facts"]


def section_text(report, heading):
    """The text under a ``## heading`` or ``### heading``, up to the next heading of that level."""
    level = "###" if heading in SECTIONS else "##"
    match = re.search(
        rf"^{level} {heading}\n(.*?)(?=^#{{2,{len(level)}}} |\Z)", report, re.M | re.S
    )
    assert match, f"no section {heading!r}"
    return match.group(1).strip()


class TopicSearch:
    """Answers a question with the cards whose topic it asks about (like a real search)."""

    def __init__(self, cards, first=None):
        self.cards, self.first, self.calls = cards, first, []

    def __call__(self, query, top_k, animal_label):
        self.calls.append((query, top_k, animal_label))
        if len(self.calls) == 1 and self.first is not None:
            return list(self.first)
        asked = query.split(": ", 1)[1].split()[0].lower()  # e.g. "behavior"
        hits = [c for c in self.cards if c["topic"].lower().startswith(asked)]
        return hits[:top_k]


ALL_CARDS = [doc(f"KB-06-0{i}", distance=0.3, topic=t) for i, t in enumerate(TOPICS, start=1)]


# --- the report template --------------------------------------------------------


def test_success_report_has_every_required_part():
    state = run(stub_classifier("Elephant", 0.97), StubSearch(GOOD_DOCS))
    report = state["report"]
    for heading in ["Animal identification", "Retrieved animal information", "Evidence"]:
        assert section_text(report, heading)
    for heading in SECTIONS:
        assert re.search(r"\[\d\]", section_text(report, heading))
    system = section_text(report, "System information")
    assert "Classification status: confident (97.0% >= threshold 84.0%)" in system
    assert "Retrieval status: enough evidence: 5 fitting passage(s)" in system
    assert "Report status: success" in system and "Warnings:" in system
    assert (
        "Predicted animal: **Elephant**" in report and "Classification confidence: 97.0%" in report
    )


def test_every_fact_is_quoted_from_a_retrieved_passage_with_its_reference():
    state = run(stub_classifier(), StubSearch(GOOD_DOCS))
    evidence = section_text(state["report"], "Evidence")
    refs = dict(re.findall(r"^\| \[(\d)\] \| (KB-\d\d-\d\d) \|", evidence, re.M))
    assert sorted(refs.values()) == sorted(d["record_id"] for d in GOOD_DOCS)
    by_id = {d["record_id"]: d for d in GOOD_DOCS}
    info = section_text(state["report"], "Retrieved animal information")
    facts = re.findall(r"^(?!#|_)(.+) \[(\d)\]$", info, re.M)
    assert len(facts) == len(GOOD_DOCS)
    for text, ref in facts:
        assert text == by_id[refs[ref]]["text"]  # word for word, nothing added


def test_cards_go_to_the_right_sections():
    state = run(stub_classifier(), StubSearch(GOOD_DOCS))
    report = state["report"]
    assert "KB-06-01" in section_text(report, "Evidence")
    assert "fact from KB-06-01" in section_text(report, "General description")
    assert "fact from KB-06-04" in section_text(report, "Behavior")
    assert "fact from KB-06-05" in section_text(report, "Interesting facts")
    assert agent.section_for("Behavior and adaptations") == "Behavior"
    assert agent.section_for("Ecological role and interesting facts") == "Interesting facts"
    assert agent.section_for("Something else") is None


def test_an_empty_section_says_so_and_is_warned_about():
    docs = [doc("KB-06-01", topic="Identification"), doc("KB-06-02", topic="Diet and feeding")]
    state = run(stub_classifier(), StubSearch(docs))  # stub answers the same to every question
    assert state["status"] == agent.SUCCESS
    assert "No retrieved passage covers this section" in section_text(state["report"], "Habitat")
    assert "No retrieved passage covers: Habitat, Behavior, Interesting facts" in state["report"]


@pytest.mark.parametrize(
    ("classify_fn", "search", "status", "phrases"),
    [
        (
            stub_classifier("Cat", 0.55),
            StubSearch(GOOD_DOCS),
            agent.UNCERTAIN,
            ["(uncertain, may be wrong)", "Retrieval status: skipped", "Low confidence: Cat"],
        ),
        (
            stub_classifier(),
            StubSearch([]),
            agent.NO_EVIDENCE,
            ["Not enough evidence", "fallback search used", "rather than guessing"],
        ),
        (
            lambda p: (_ for _ in ()).throw(OSError("bad file")),
            StubSearch(GOOD_DOCS),
            agent.ERROR,
            ["could not be classified", "Classification status: failed", "Error: classify_image"],
        ),
    ],
)
def test_reports_without_facts_explain_why(classify_fn, search, status, phrases):
    state = run(classify_fn, search)
    assert state["status"] == status
    assert "KB-" not in state["report"]
    assert "No knowledge-base passages were used" in section_text(state["report"], "Evidence")
    assert f"Report status: {status}" in state["report"]
    for phrase in phrases:
        assert phrase in state["report"]


# --- filling report sections the main search left empty ---------------------------


def test_gap_search_fills_a_section_the_main_search_missed():
    first = [d for d in ALL_CARDS if not d["topic"].startswith("Behavior")][:5]
    search = TopicSearch(ALL_CARDS, first=first)
    state = run(stub_classifier(), search)
    assert state["status"] == agent.SUCCESS
    assert search.calls[1:] == [("Elephant: behavior", agent.GAP_SEARCH_K, "Elephant")]
    assert "fact from KB-06-04" in section_text(state["report"], "Behavior")
    assert "No retrieved passage covers" not in state["report"]


def test_no_gap_search_when_every_section_is_covered_or_nothing_was_found():
    search = StubSearch(GOOD_DOCS)
    run(stub_classifier(), search)
    assert len(search.calls) == 1
    empty = StubSearch([])
    run(stub_classifier(), empty)
    assert len(empty.calls) == 1 + len(agent_topics())  # main + fallback only, no gap search


def test_gap_search_cannot_add_another_animals_card():
    dog = doc("KB-05-04", label="Dog", topic="Behavior and communication")
    search = TopicSearch([dog], first=[d for d in GOOD_DOCS if "Behavior" not in d["topic"]])
    state = run(stub_classifier(), search)
    assert "KB-05-04" not in state["report"]


def agent_topics():
    from retrieve import QUERY_TOPICS

    return QUERY_TOPICS


# --- LangSmith tracing -------------------------------------------------------------


class RecordingClient(langsmith.Client):
    """A LangSmith client that keeps the runs instead of sending them."""

    def __init__(self):
        super().__init__(api_key="fake", api_url="http://127.0.0.1:9", auto_batch_tracing=False)
        self.created, self.updated = [], {}

    def create_run(self, name, inputs, run_type, **kwargs):
        self.created.append({"name": name, "run_type": run_type, "inputs": inputs, **kwargs})

    def update_run(self, run_id, **kwargs):
        self.updated[str(run_id)] = kwargs


def traced_run(classify_fn, search_fn, **kwargs):
    client = RecordingClient()
    app = agent.build_graph(classify_fn=classify_fn, search_fn=search_fn)
    with tracing_context(enabled=True, client=client, project_name="test"):
        state = agent.run_agent("photo.jpg", app, **kwargs)
    wait_for_all_tracers()
    return state, client


def test_trace_shows_nodes_tools_and_route_decisions_in_order():
    run_id = uuid.uuid4()
    state, client = traced_run(
        stub_classifier(),
        StubSearch(GOOD_DOCS),
        tags=["success"],
        metadata={"case": "x"},
        run_id=run_id,
    )
    names = [r["name"] for r in client.created]
    assert names == [
        agent.RUN_NAME,
        "classify_image",
        "classifier",
        "check_prediction",
        "route_after_prediction",
        "retrieve_information",
        "knowledge_base_search",
        "check_evidence",
        "route_after_evidence",
        "generate_report",
        "finish",
    ]
    root = client.created[0]
    assert root["id"] == run_id and "success" in root["tags"]
    assert root["extra"]["metadata"]["case"] == "x"
    assert root["extra"]["metadata"]["image_path"] == "photo.jpg"
    kinds = {r["name"]: r["run_type"] for r in client.created}
    assert kinds["classifier"] == "tool" and kinds["knowledge_base_search"] == "retriever"
    # what the search was asked and what it found are both in the trace
    search_run = next(r for r in client.created if r["name"] == "knowledge_base_search")
    assert search_run["inputs"]["animal_label"] == "Elephant"
    found = client.updated[str(search_run["id"])]["outputs"]["documents"]
    assert [d["metadata"]["record_id"] for d in found] == [d["record_id"] for d in GOOD_DOCS]
    assert client.updated[str(run_id)]["outputs"]["status"] == state["status"] == agent.SUCCESS


def test_trace_of_the_missing_evidence_route_shows_the_retry_and_fallback():
    _, client = traced_run(stub_classifier(), StubSearch([]))
    routes = [
        client.updated[str(r["id"])]["outputs"]["output"]
        for r in client.created
        if r["name"] == "route_after_evidence"
    ]
    assert routes == ["retry", "give_up"]
    searches = [r for r in client.created if r["name"] == "knowledge_base_search"]
    assert len(searches) == 1 + len(agent_topics())


def test_tracing_is_off_in_tests_and_wrappers_change_nothing():
    assert not langsmith.utils.tracing_is_enabled()
    wrapped = agent.traced_search(lambda q, k, label: [doc("KB-06-01")])
    assert wrapped("q", 1, None) == [doc("KB-06-01")]
    assert agent.traced_classifier(lambda p: {"Cat": 1.0})("x.jpg") == {"Cat": 1.0}
