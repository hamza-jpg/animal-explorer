"""Tasks 4, 5 and 7: LangGraph StateGraph agent.

Nodes: classify_image -> check_prediction -> retrieve_information
-> check_evidence -> generate_report -> finish, with at least two
conditional routes (low confidence, insufficient evidence) and a bounded flow.
Export the graph to results/langgraph_workflow.png (or .mmd).
"""

from typing import TypedDict


class AgentState(TypedDict, total=False):
    image_path: str
    predicted_class: str
    confidence: float
    retrieved_docs: list
    evidence_ok: bool
    report: str
    status: str
    errors: list


def build_graph():
    raise NotImplementedError


def export_graph(app, path: str = "results/langgraph_workflow.png") -> None:
    raise NotImplementedError
