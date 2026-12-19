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

    classify_fn = classify_fn or default_classify
    search_fn = search_fn or default_search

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


# --- Report templates (simple for now; Phase 7 adds the full report) ------------


def _percent(p: float | None) -> str:
    return "unknown" if p is None else f"{p:.1%}"


def render_report(state: AgentState, status: str, threshold: float) -> str:
    """A short Markdown report. Every fact is quoted from a retrieved passage."""
    lines = ["# Animal Explorer report", "", f"Image: `{state.get('image_path', '')}`", ""]
    if status == ERROR:
        lines += [
            "## Result: could not classify the image",
            "",
            *[f"- {e}" for e in state.get("errors", [])],
        ]
        return "\n".join(lines) + "\n"

    label, confidence = state["predicted_class"], state["confidence"]
    lines += [
        "## Identification",
        "",
        f"- Predicted animal: **{label}**",
        f"- Confidence: {_percent(confidence)} (threshold {_percent(threshold)})",
        "- Top guesses: "
        + ", ".join(f"{name} {_percent(p)}" for name, p in state.get("top_candidates", [])),
        "",
    ]
    if status == UNCERTAIN:
        lines += [
            "## Result: uncertain",
            "",
            f"The model is not sure enough: {_percent(confidence)} is below the "
            f"{_percent(threshold)} threshold, so **{label}** may be wrong. No facts are "
            "given, because they could describe the wrong animal. Try a clearer photo "
            "of a single animal.",
        ]
    elif status == NO_EVIDENCE:
        lines += [
            "## Result: not enough evidence",
            "",
            f"The knowledge base did not return enough fitting information about {label} "
            f"({state.get('evidence_reason', 'no passages')}). No facts are given rather "
            "than guessing.",
        ]
        if state.get("errors"):
            lines += ["", *[f"- {e}" for e in state["errors"]]]
    else:
        lines += ["## Facts from the knowledge base", ""]
        lines += [
            f"- **{d['topic']}** [{d['record_id']}]: {d['text']}" for d in state["evidence_docs"]
        ]
        lines += ["", "## Evidence", ""]
        lines += [
            f"- {d['record_id']} ({d['topic']}), distance {d['distance']:.3f}; "
            f"sources: {'; '.join(d.get('sources', [])) or 'none listed'}"
            for d in state["evidence_docs"]
        ]
    lines += [
        "",
        "## Limitations",
        "",
        "The classifier can be confidently wrong (some validation mistakes had over 99% "
        "confidence), and the facts are only as complete as the knowledge base.",
    ]
    return "\n".join(lines) + "\n"


# --- Running and exporting --------------------------------------------------------


def run_agent(image_path: str | Path, app=None) -> AgentState:
    """Run the compiled graph on one image and return the final state."""
    app = app or build_graph()
    return app.invoke(
        {"image_path": str(image_path), "errors": [], "steps": []},
        config={"recursion_limit": RECURSION_LIMIT, "run_name": "animal-explorer-agent"},
    )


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
    mmd_path.write_text(label_routes(graph.draw_mermaid()))
    written = [mmd_path]
    try:
        from langchain_core.runnables.graph_mermaid import draw_mermaid_png

        Path(png_path).write_bytes(draw_mermaid_png(mmd_path.read_text()))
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
