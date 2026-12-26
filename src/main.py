"""Entry point: run the LangGraph agent on one image and print its report.

    python src/main.py path/to/image.jpg
    python src/main.py path/to/image.jpg --save results/sample_reports/cat.md
    python src/main.py path/to/image.jpg --json     # the whole final state

Needs models/best_model.pt and the chroma_db/ folder
(``python src/build_vector_db.py``). Every run is traced in LangSmith when
LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set in .env (never committed);
``python src/record_traces.py`` records the three example traces.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from config import CONFIDENCE_THRESHOLD, TOP_K


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Animal Explorer agent")
    parser.add_argument("image", help="path to an animal image")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--save", type=Path, help="also write the report to this file")
    parser.add_argument("--json", action="store_true", help="print the final state as JSON")
    args = parser.parse_args(argv)

    from agent import build_graph, run_agent

    start = time.perf_counter()
    state = run_agent(args.image, build_graph(threshold=args.threshold, top_k=args.top_k))
    seconds = time.perf_counter() - start
    if args.json:
        print(json.dumps({**state, "seconds": round(seconds, 2)}, indent=2, default=str))
    else:
        print(state["report"])
        print(f"status: {state['status']} | path: {' -> '.join(state['steps'])} | {seconds:.1f} s")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(state["report"], encoding="utf-8")
    return 1 if state["status"] == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
