"""Tasks 4 and 5: the LangGraph agent that ties classifier, search and report together.

In plain words: the agent is a little flowchart. A note (the *state*) is passed
from box to box, and every box (a *node*) reads the note, does one job and
writes its result on the note:

    classify_image        look at the photo: which animal, how sure?
    check_prediction      sure enough? (confidence >= CONFIDENCE_THRESHOLD)
    retrieve_information  look up fact cards about that animal in ChromaDB
    check_evidence        did we find enough cards that really fit?
    generate_report       write the report from a template
    finish                stamp the final status and hand the note back

Two crossroads (conditional routes) pick the next box:

- after check_prediction: sure -> retrieve_information; not sure (or the photo
  could not be read) -> generate_report, which writes an "uncertain" (or
  "error") report and gives no facts, because they might be about the wrong
  animal;
- after check_evidence: enough cards -> generate_report; too few -> try once
  more with a different search (the fallback), and if that also fails ->
  generate_report with a "no evidence" report.

It cannot run forever: the only loop (search again) is allowed
``MAX_RETRIEVAL_ATTEMPTS`` times, and LangGraph is also told to stop after
``RECURSION_LIMIT`` steps, which is more than the longest real path (8 steps).

    python src/agent.py --export   # writes results/langgraph_workflow.mmd and .png
"""

from __future__ import annotations

import argparse
import operator
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, TypedDict

from config import CONFIDENCE_THRESHOLD, RESULTS_DIR, TOP_K

MAX_RETRIEVAL_ATTEMPTS = 2  # the first search plus one fallback search
FALLBACK_K_PER_TOPIC = 3  # cards per topic question in the fallback search
MIN_EVIDENCE_DOCS = 2  # at least two fitting cards before we write facts
# Cosine distance. On the real KB the filtered class-name queries (Phase 5,
# no images involved) match their cards at 0.24-0.48, a cat question against
# dog cards at 0.57+ and an off-topic question at 0.89+.
MAX_EVIDENCE_DISTANCE = 0.6
GAP_SEARCH_K = 6  # every card of one animal (there are six), then picked by topic
RECURSION_LIMIT = 12  # LangGraph's step cap; the longest path takes 8
GRAPH_MMD_PATH = RESULTS_DIR / "langgraph_workflow.mmd"
GRAPH_PNG_PATH = RESULTS_DIR / "langgraph_workflow.png"

# Final statuses
SUCCESS, UNCERTAIN, NO_EVIDENCE, ERROR = "success", "uncertain", "no_evidence", "error"


class AgentState(TypedDict, total=False):
    """The note passed between nodes. Each node returns only the keys it changes."""

    image_path: str
    predicted_class: str | None
    confidence: float | None
    top_candidates: list  # [(label, probability), ...] best first, top 3
    prediction_check: str  # "confident", "uncertain" or "error"
    retrieved_docs: list  # passages from the latest search (dicts)
    evidence_docs: list  # fitting passages from all searches so far, used by the report
    retrieval_attempts: int
    evidence_ok: bool
    evidence_reason: str
    report: str
    status: str  # success / uncertain / no_evidence / error
    errors: Annotated[list, operator.add]  # every node can add a message
    steps: Annotated[list, operator.add]  # the path taken, node by node


# --- Default tools (the real classifier and the real ChromaDB search) ---------


def default_classify(image_path: str) -> dict[str, float]:
    from classify import predict_proba

    return predict_proba(image_path)


def default_search(query: str, top_k: int, animal_label: str | None) -> list[dict]:
    from retrieve import search

    return search(query, top_k=top_k, animal_label=animal_label)


# --- LangSmith tracing wrappers ----------------------------------------------------
#
# LangGraph already traces every node and both route functions when tracing is
# on (LANGSMITH_TRACING=true and LANGSMITH_API_KEY set, e.g. in .env). These
# wrappers add the two tools inside the nodes, so a trace also shows what the
# classifier returned and what each ChromaDB search was asked and found.


def traced_classifier(fn: Callable[[str], dict[str, float]]):
    from langsmith import traceable

    return traceable(name="classifier", run_type="tool")(fn)


def _search_outputs(docs) -> dict:
    """Show search results as documents in LangSmith (text plus record ID, topic, distance)."""
    return {
        "documents": [
            {
                "type": "Document",
                "page_content": d.get("text", ""),
                "metadata": {
                    k: d.get(k) for k in ("record_id", "animal_label", "topic", "distance")
                },
            }
            for d in (docs or [])
        ]
    }


def traced_search(fn: Callable[[str, int, str | None], list[dict]]):
    from langsmith import traceable

    return traceable(
        name="knowledge_base_search", run_type="retriever", process_outputs=_search_outputs
    )(fn)


# --- Graph ---------------------------------------------------------------------


def build_graph(
    classify_fn: Callable[[str], dict[str, float]] | None = None,
    search_fn: Callable[[str, int, str | None], list[dict]] | None = None,
    threshold: float = CONFIDENCE_THRESHOLD,
    top_k: int = TOP_K,
):
    """Build and compile the StateGraph.

    ``classify_fn(image_path) -> {class: probability}`` and
    ``search_fn(query, top_k, animal_label) -> passages`` default to the real
    model and ChromaDB; tests pass stand-ins.
    """
    from langgraph.graph import END, START, StateGraph

    from retrieve import QUERY_TOPICS, build_query

    # Wrapped so each call is its own step in a LangSmith trace (inputs and
    # outputs visible); with tracing off the wrappers just call the function.
    classify_fn = traced_classifier(classify_fn or default_classify)
    search_fn = traced_search(search_fn or default_search)

    def classify_image(state: AgentState) -> dict:
        try:
            probs = classify_fn(state["image_path"])
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            label, confidence = ranked[0]
            return {
                "predicted_class": label,
                "confidence": float(confidence),
                "top_candidates": [(name, float(p)) for name, p in ranked[:3]],
                "steps": ["classify_image"],
            }
        except Exception as exc:  # unreadable photo, missing checkpoint, ...
            return {
                "predicted_class": None,
                "confidence": None,
                "errors": [f"classify_image: {type(exc).__name__}: {exc}"],
                "steps": ["classify_image"],
            }

    def check_prediction(state: AgentState) -> dict:
        if state.get("predicted_class") is None:
            check = "error"
        elif state["confidence"] < threshold:
            check = "uncertain"
        else:
            check = "confident"
        return {"prediction_check": check, "steps": ["check_prediction"]}

    def retrieve_information(state: AgentState) -> dict:
        label = state["predicted_class"]
        attempt = state.get("retrieval_attempts", 0) + 1
        try:
            if attempt == 1:  # one question covering every report topic
                docs = search_fn(build_query(label), top_k, label)
                docs = docs + fill_report_gaps(docs, label, search_fn)
            else:
                # Fallback: one short question per report topic, over ALL cards
                # (no label filter), so a card whose label metadata does not
                # match exactly can still be found. check_evidence still keeps
                # only cards about the predicted animal, so no other animal's
                # facts can get into the report. It cannot invent cards: if the
                # knowledge base has none for this animal, the run ends with a
                # no-evidence report.
                docs, seen = [], set()
                for topic in QUERY_TOPICS:
                    for doc in search_fn(f"{label}: {topic}", FALLBACK_K_PER_TOPIC, None):
                        if doc["record_id"] not in seen:
                            seen.add(doc["record_id"])
                            docs.append(doc)
                docs = sorted(docs, key=lambda d: d["distance"])[:top_k]
            return {
                "retrieved_docs": docs,
                "retrieval_attempts": attempt,
                "steps": ["retrieve_information"],
            }
        except Exception as exc:  # e.g. the ChromaDB folder was never built
            return {
                "retrieved_docs": [],
                "retrieval_attempts": attempt,
                "errors": [f"retrieve_information: {type(exc).__name__}: {exc}"],
                "steps": ["retrieve_information"],
            }

    def check_evidence(state: AgentState) -> dict:
        label = state["predicted_class"]
        docs = state.get("retrieved_docs", [])
        # keep fitting passages from earlier attempts too (no duplicates)
        fitting = {d["record_id"]: d for d in state.get("evidence_docs", [])}
        for d in docs:
            if d.get("animal_label") == label and d.get("distance", 2.0) <= MAX_EVIDENCE_DISTANCE:
                fitting.setdefault(d["record_id"], d)
        fitting = sorted(fitting.values(), key=lambda d: d["distance"])
        ok = len(fitting) >= MIN_EVIDENCE_DOCS
        reason = (
            f"{len(fitting)} fitting passages about {label} so far "
            f"({len(docs)} retrieved this time) "
            f"with distance <= {MAX_EVIDENCE_DISTANCE} (need {MIN_EVIDENCE_DOCS}), "
            f"attempt {state.get('retrieval_attempts', 0)} of {MAX_RETRIEVAL_ATTEMPTS}"
        )
        return {
            "evidence_docs": fitting,
            "evidence_ok": ok,
            "evidence_reason": reason,
            "steps": ["check_evidence"],
        }

    def generate_report(state: AgentState) -> dict:
        status = report_status(state)
        return {
            "status": status,
            "report": render_report(state, status, threshold),
            "steps": ["generate_report"],
        }

    def finish(state: AgentState) -> dict:
        return {"status": state.get("status") or report_status(state), "steps": ["finish"]}

    graph = StateGraph(AgentState)
    for node in (
        classify_image,
        check_prediction,
        retrieve_information,
        check_evidence,
        generate_report,
        finish,
    ):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "classify_image")
    graph.add_edge("classify_image", "check_prediction")
    graph.add_conditional_edges(
        "check_prediction", route_after_prediction, ROUTES["check_prediction"]
    )
    graph.add_edge("retrieve_information", "check_evidence")
    graph.add_conditional_edges("check_evidence", route_after_evidence, ROUTES["check_evidence"])
    graph.add_edge("generate_report", "finish")
    graph.add_edge("finish", END)
    return graph.compile()


def fill_report_gaps(docs: list[dict], label: str, search_fn) -> list[dict]:
    """Top up the search so every report section can get a passage.

    The main search keeps the ``top_k`` (5) closest of an animal's six cards,
    so one report section is often left without a passage (Phase 5 found
    behaviour and life cycle are the ones most often cut). For each empty
    section this asks one short question, filtered to the predicted animal,
    and keeps the closest card whose topic (from its metadata) belongs to
    that section. A short question alone is not enough: for Spider, "behavior"
    ranks the behaviour card only fourth of six, because every card is about
    spiders. It runs only when the main search
    already found at least one card about this animal: it fills gaps, it does
    not replace the missing-evidence route. check_evidence still applies the
    same distance limit to these cards.
    """
    if not any(d.get("animal_label") == label for d in docs):
        return []
    seen = {d["record_id"] for d in docs}
    covered = {section_for(d.get("topic", "")) for d in docs if d.get("animal_label") == label}
    extra = []
    for section, _, question in REPORT_SECTIONS:
        if section in covered:
            continue
        for d in search_fn(f"{label}: {question}", GAP_SEARCH_K, label):
            # keep the closest new card that really belongs to this section
            if d["record_id"] not in seen and section_for(d.get("topic", "")) == section:
                seen.add(d["record_id"])
                extra.append(d)
                break
    return extra


# --- Routing decisions (plain functions, unit tested) ---------------------------

# decision -> next node, for both crossroads
ROUTES = {
    "check_prediction": {
        "confident": "retrieve_information",
        "uncertain": "generate_report",
        "error": "generate_report",
    },
    "check_evidence": {
        "enough": "generate_report",
        "retry": "retrieve_information",
        "give_up": "generate_report",
    },
}


def route_after_prediction(state: AgentState) -> str:
    """Confident -> search; uncertain or error -> straight to the report."""
    check = state.get("prediction_check")
    return check if check in ("confident", "uncertain") else "error"


def route_after_evidence(state: AgentState) -> str:
    """Enough evidence -> report; too little -> retry once, then give up."""
    if state.get("evidence_ok"):
        return "enough"
    if state.get("retrieval_attempts", 0) < MAX_RETRIEVAL_ATTEMPTS:
        return "retry"
    return "give_up"


def report_status(state: AgentState) -> str:
    check = state.get("prediction_check")
    if check == "error" or check is None:
        return ERROR
    if check == "uncertain":
        return UNCERTAIN
    return SUCCESS if state.get("evidence_ok") else NO_EVIDENCE


# --- Report template ------------------------------------------------------------

# Report section -> the knowledge-base topics that fill it. Each animal has six
# cards; "Interesting facts" takes the life-cycle and ecological-role cards.
# The last item is the short question fill_report_gaps asks when a section is empty.
REPORT_SECTIONS = (
    ("General description", ("Identification",), "identification and physical characteristics"),
    ("Habitat", ("Habitat and distribution",), "habitat and distribution"),
    ("Diet", ("Diet and feeding",), "diet and feeding"),
    ("Behavior", ("Behavior and adaptations", "Behavior and communication"), "behavior"),
    (
        "Interesting facts",
        ("Life cycle and reproduction", "Ecological role and interesting facts"),
        "ecological role and interesting facts",
    ),
)
CONFIDENT_MISTAKE_WARNING = (
    "A confident answer can still be wrong: on the test set some mistakes were made "
    "with almost 100% confidence. The facts describe the predicted animal, so they are "
    "only right for this photo if the prediction is right."
)


def _percent(p: float | None) -> str:
    return "unknown" if p is None else f"{p:.1%}"


def section_for(topic: str) -> str | None:
    """The report section a knowledge-base topic belongs to (None if it fits none)."""
    for section, topics, _ in REPORT_SECTIONS:
        if topic in topics or any(topic.startswith(t.split(" and ")[0]) for t in topics):
            return section
    return None


def classification_status(state: AgentState, threshold: float) -> str:
    check = state.get("prediction_check")
    confidence = _percent(state.get("confidence"))
    if check == "confident":
        return f"confident ({confidence} >= threshold {_percent(threshold)})"
    if check == "uncertain":
        return f"uncertain ({confidence} < threshold {_percent(threshold)})"
    return "failed (the image could not be classified)"


def retrieval_status(state: AgentState) -> str:
    attempts = state.get("retrieval_attempts", 0)
    if attempts == 0:
        return "skipped (no search for an uncertain or failed classification)"
    used = len(state.get("evidence_docs", []))
    outcome = "enough evidence" if state.get("evidence_ok") else "not enough evidence"
    fallback = ", fallback search used" if attempts > 1 else ""
    return (
        f"{outcome}: {used} fitting passage(s) about {state.get('predicted_class')} "
        f"(need {MIN_EVIDENCE_DOCS}), {attempts} search attempt(s) of "
        f"{MAX_RETRIEVAL_ATTEMPTS}{fallback}"
    )


def report_warnings(state: AgentState, status: str) -> list[str]:
    warnings = []
    if status == ERROR:
        warnings.append("No prediction was made, so no facts are given.")
    if status == UNCERTAIN:
        others = ", ".join(
            f"{name} {_percent(p)}" for name, p in state.get("top_candidates", [])[1:]
        )
        warnings.append(
            f"Low confidence: {state.get('predicted_class')} may be wrong"
            + (f" (other guesses: {others})" if others else "")
            + ". No facts are given, because they could describe the wrong animal. "
            "Try a clearer photo with one animal."
        )
    if status == NO_EVIDENCE:
        warnings.append(
            f"The knowledge base gave too little fitting information about "
            f"{state.get('predicted_class')}, so no facts are given rather than guessing."
        )
    if state.get("retrieval_attempts", 0) > 1 and status == SUCCESS:
        warnings.append("The first search found too little; the facts come from the fallback.")
    if status == SUCCESS:
        found = {section_for(d.get("topic", "")) for d in state.get("evidence_docs", [])}
        missing = [name for name, _, _ in REPORT_SECTIONS if name not in found]
        if missing:
            warnings.append(
                "No retrieved passage covers: " + ", ".join(missing) + " (see the section)."
            )
        warnings.append(CONFIDENT_MISTAKE_WARNING)
    warnings += [f"Error: {e}" for e in state.get("errors", [])]
    return warnings


def render_report(state: AgentState, status: str, threshold: float) -> str:
    """The final Markdown report, filled in from a fixed template.

    Every sentence under "Retrieved animal information" is copied from a
    retrieved knowledge-base passage and ends with that passage's reference
    number, which points to its row in the Evidence table. Nothing is made up:
    a section without a passage says so.
    """
    label = state.get("predicted_class")
    evidence = state.get("evidence_docs", []) if status == SUCCESS else []
    refs = {d["record_id"]: n for n, d in enumerate(evidence, start=1)}

    lines = [
        f"# Animal Explorer report: {label or 'unknown'}",
        "",
        f"Image: `{state.get('image_path', '')}`",
        "",
        "## Animal identification",
        "",
    ]
    if status == ERROR:
        lines += ["- Predicted animal: none (the image could not be classified)"]
    else:
        lines += [
            f"- Predicted animal: **{label}**"
            + (" (uncertain, may be wrong)" if status == UNCERTAIN else ""),
            f"- Classification confidence: {_percent(state.get('confidence'))} "
            f"(threshold {_percent(threshold)})",
            "- Top 3 guesses: "
            + ", ".join(f"{name} {_percent(p)}" for name, p in state.get("top_candidates", [])),
        ]

    lines += ["", "## Retrieved animal information", ""]
    if not evidence:
        reason = {
            ERROR: "No information was retrieved, because there is no prediction.",
            UNCERTAIN: "Not retrieved: the prediction is uncertain, and facts about a wrong "
            "guess would be confidently wrong.",
            NO_EVIDENCE: "Not enough evidence: the knowledge base did not return enough "
            f"fitting passages about {label}, so no facts are given.",
        }[status]
        lines += [f"_{reason}_"]
    else:
        for section, _, _ in REPORT_SECTIONS:
            docs = [d for d in evidence if section_for(d.get("topic", "")) == section]
            lines += [f"### {section}", ""]
            if docs:
                lines += [f"{d['text']} [{refs[d['record_id']]}]" for d in docs]
            else:
                lines += ["_No retrieved passage covers this section._"]
            lines += [""]
        lines.pop()

    lines += ["", "## Evidence", ""]
    if evidence:
        lines += [
            "| Ref | Record | Topic | Distance | Sources |",
            "| --- | --- | --- | --- | --- |",
            *[
                f"| [{refs[d['record_id']]}] | {d['record_id']} | {d['topic']} | "
                f"{d['distance']:.3f} | {'; '.join(d.get('sources', [])) or 'none listed'} |"
                for d in evidence
            ],
            "",
            "Distance is the cosine distance between the search question and the passage "
            f"(0 = same meaning; passages farther than {MAX_EVIDENCE_DISTANCE} are not used).",
        ]
    else:
        lines += ["_No knowledge-base passages were used._"]

    lines += [
        "",
        "## System information",
        "",
        f"- Classification status: {classification_status(state, threshold)}",
        f"- Retrieval status: {retrieval_status(state)}",
        f"- Report status: {status}",
        f"- Workflow path: {' -> '.join([*state.get('steps', []), 'generate_report', 'finish'])}",
        "- Warnings:",
        *[f"  - {w}" for w in report_warnings(state, status)],
    ]
    return "\n".join(lines) + "\n"


# --- Running and exporting --------------------------------------------------------


RUN_NAME = "animal-explorer-agent"  # the name of every run in LangSmith


def run_agent(
    image_path: str | Path,
    app=None,
    *,
    tags: list[str] | None = None,
    metadata: dict | None = None,
    run_id=None,
) -> AgentState:
    """Run the compiled graph on one image and return the final state.

    ``tags``, ``metadata`` and ``run_id`` are passed on to LangSmith, so a run
    can be found again (``record_traces.py`` uses them); they change nothing else.
    """
    app = app or build_graph()
    config = {
        "recursion_limit": RECURSION_LIMIT,
        "run_name": RUN_NAME,
        "tags": list(tags or []),
        "metadata": {"image_path": str(image_path), **(metadata or {})},
    }
    if run_id is not None:
        config["run_id"] = run_id
    return app.invoke({"image_path": str(image_path), "errors": [], "steps": []}, config=config)


def label_routes(mermaid: str) -> str:
    """Show every decision on its arrow.

    LangGraph draws one arrow per pair of boxes and keeps only one decision
    name, so "uncertain" and "error" (both lead to generate_report) would show
    as one. This writes all decision names that share an arrow on it.
    """
    import re

    def relabel(match: re.Match) -> str:
        source, target = match.group(1), match.group(3)
        names = [d for d, t in ROUTES.get(source, {}).items() if t == target]
        label = " / ".join(names) if names else match.group(2)
        return f"{source} -. &nbsp;{label}&nbsp; .-> {target};"

    return re.sub(r"(\w+) -\. &nbsp;(.+?)&nbsp; \.-> (\w+);", relabel, mermaid)


def export_graph(app=None, png_path: Path = GRAPH_PNG_PATH, mmd_path: Path = GRAPH_MMD_PATH):
    """Write the flowchart as Mermaid text (always) and as a PNG (needs internet).

    The PNG is drawn by the mermaid.ink web service through LangGraph's
    ``draw_mermaid_png``; if that is unreachable, only the .mmd file is written.
    Returns the paths that were written.
    """
    app = app or build_graph(classify_fn=lambda _: {}, search_fn=lambda *_: [])
    graph = app.get_graph()
    mmd_path = Path(mmd_path)
    mmd_path.parent.mkdir(parents=True, exist_ok=True)
    mmd_path.write_text(label_routes(graph.draw_mermaid()), encoding="utf-8")
    written = [mmd_path]
    try:
        from langchain_core.runnables.graph_mermaid import draw_mermaid_png

        Path(png_path).write_bytes(draw_mermaid_png(mmd_path.read_text(encoding="utf-8")))
        written.append(Path(png_path))
    except Exception as exc:  # offline, or mermaid.ink blocked
        print(f"PNG not written ({type(exc).__name__}); paste {mmd_path} into mermaid.live")
    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build the agent graph and export it.")
    parser.add_argument("--export", action="store_true", help="write the .mmd and .png")
    args = parser.parse_args(argv)
    if args.export:
        for path in export_graph():
            print(f"wrote {path}")
    else:
        app = build_graph(classify_fn=lambda _: {}, search_fn=lambda *_: [])
        print(label_routes(app.get_graph().draw_mermaid()))


if __name__ == "__main__":
    main()
