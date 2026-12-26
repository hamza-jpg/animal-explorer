"""Task 6: record the three required LangSmith traces and save their links.

In plain words: LangSmith is a website that keeps a "flight recorder" of every
agent run: which boxes of the flowchart ran, in which order, what each one got
and gave back, and which way each crossroad went. This script runs the real
agent (real model, real ChromaDB) on three photos picked to show the three
cases the assignment asks for:

    success           a clear cat photo: confident, five facts, full report
    uncertain         a flock of sheep far away: the model guesses Cow at 44%,
                      which is below the 0.84 line, so no facts are given
                      (the guess is also wrong, which is exactly why)
    missing_evidence  a clear sheep photo, searched in a temporary copy of the
                      knowledge base with the six Sheep cards taken out, so
                      the search finds nothing, retries once and gives up

The photos are validation images (never test images), chosen from
results/val_predictions.csv. They are copied out of the dataset into
data/trace_images/ (git-ignored) with their original bytes.

    python src/record_traces.py --check     # only tests the key (sends no trace)
    python src/record_traces.py --dry-run   # tracing off, no key needed: just the reports
    python src/record_traces.py             # sends the 3 traces to LangSmith
    python src/record_traces.py --share     # ... and makes public links for the grader

The LangSmith key is read from .env (git-ignored) by config.py and is never
printed or written to any file. Writes results/sample_reports/trace_<case>.md,
and (not in --dry-run) results/langsmith_traces.md and .json with the links.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from config import (
    CONFIDENCE_THRESHOLD,
    DATA_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SAMPLE_REPORTS_DIR,
    SPLIT_PATH,
)

TRACE_IMAGES_DIR = DATA_DIR / "trace_images"
TRACES_MD = RESULTS_DIR / "langsmith_traces.md"
TRACES_JSON = RESULTS_DIR / "langsmith_traces.json"
DEFAULT_PROJECT = "animal-explorer"


@dataclass(frozen=True)
class TraceCase:
    name: str
    row: int  # row number in the Animals-10 dataset (a validation row)
    true_label: str
    expected_status: str
    story: str
    remove_label: str | None = None  # take this animal's cards out of a temporary KB


CASES = (
    TraceCase(
        "success",
        1631,
        "Cat",
        "success",
        "Clear photo of a cat: confident prediction, enough evidence, full report.",
    ),
    TraceCase(
        "uncertain",
        17376,
        "Sheep",
        "uncertain",
        "A distant flock of sheep: the model's best guess (Cow) is below the threshold, "
        "so the agent says it is unsure and gives no facts. The guess is also wrong.",
    ),
    TraceCase(
        "missing_evidence",
        16404,
        "Sheep",
        "no_evidence",
        "Clear photo of a sheep, searched in a temporary knowledge base without the Sheep "
        "cards: two searches find nothing that fits, so the report gives no facts.",
        remove_label="Sheep",
    ),
)


# --- Safety checks ------------------------------------------------------------------


def tracing_settings() -> dict:
    """What tracing will do, without ever exposing the key itself."""
    on = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).lower() == "true"
    key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or ""
    placeholder = key in ("", "your-langsmith-api-key")
    return {
        "enabled": on,
        "has_key": not placeholder,
        "project": os.getenv("LANGSMITH_PROJECT", DEFAULT_PROJECT),
    }


def check_ready_to_trace(settings: dict) -> str | None:
    """A plain-words problem if traces cannot be sent, else None."""
    if not settings["has_key"]:
        return (
            "No LangSmith key found. Copy .env.example to .env and put your key after "
            "LANGSMITH_API_KEY= (or run with --dry-run to skip LangSmith)."
        )
    if not settings["enabled"]:
        return "LANGSMITH_TRACING is not 'true' in .env, so nothing would be sent."
    return None


KEY_HELP = (
    "LangSmith did not accept the key ({error}). Usual causes:\n"
    "  1. Another region: if your LangSmith address is eu., apac., aws. or\n"
    "     azure.smith.langchain.com, set LANGSMITH_ENDPOINT in .env to that address\n"
    "     with api. added, e.g. https://aws.api.smith.langchain.com\n"
    "  2. Wrong kind of key or a copy mistake: create a Personal Access Token\n"
    "     (it starts with lsv2_pt_) and paste it with no spaces or quotes\n"
    "  3. Several workspaces: add LANGSMITH_WORKSPACE_ID=<your workspace ID> to .env"
)


def is_key_problem(exc: Exception) -> bool:
    """True for errors that mean LangSmith refuses this key (401 or 403)."""
    from langsmith.utils import LangSmithAuthError

    text = str(exc)
    return isinstance(exc, LangSmithAuthError) or "403" in text or "Forbidden" in text


def check_connection(client=None) -> str | None:
    """Ask LangSmith for one project (sends no trace). A plain-words problem, else None."""
    from langsmith import Client

    try:
        client = client or Client()
        list(client.list_projects(limit=1))
    except Exception as exc:
        if is_key_problem(exc):
            return KEY_HELP.format(error=f"{type(exc).__name__}, 401/403")
        return f"Could not reach LangSmith ({type(exc).__name__}). Check the internet connection."
    return None


def check_cases_use_validation_rows(cases=CASES, split_path: Path = SPLIT_PATH) -> None:
    """The trace photos must come from the validation split, never from test."""
    import pandas as pd

    split = pd.read_csv(split_path).set_index("index")
    for case in cases:
        row = split.loc[case.row]
        if row["split"] != "val" or row["label"] != case.true_label:
            raise ValueError(
                f"case {case.name}: row {case.row} is {row['split']}/{row['label']}, "
                f"expected val/{case.true_label}"
            )


def check_inputs() -> str | None:
    """The real model and the real ChromaDB must be there, or the traces would show errors."""
    from config import CHECKPOINT_PATH
    from retrieve import get_collection

    if not Path(CHECKPOINT_PATH).exists():
        return f"No model at {CHECKPOINT_PATH}. Copy best_model.pt into the models folder."
    try:
        get_collection()
    except (FileNotFoundError, ValueError) as exc:
        return f"ChromaDB is not ready: {exc}"
    return None


# --- Photos and knowledge base --------------------------------------------------------


def export_images(cases=CASES, out_dir: Path = TRACE_IMAGES_DIR, dataset=None) -> dict:
    """Copy each case's photo out of the dataset (original JPEG bytes). Returns name -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, missing = {}, []
    for case in cases:
        path = out_dir / f"{case.name}_row{case.row}.jpg"
        paths[case.name] = path
        if not path.exists():
            missing.append(case)
    if missing:
        if dataset is None:
            from datasets import Image

            from data import load_dataset_split

            dataset = load_dataset_split().cast_column("image", Image(decode=False))
        for case in missing:
            paths[case.name].write_bytes(dataset[case.row]["image"]["bytes"])
    return paths


def knowledge_base_without(label: str, persist_dir: Path):
    """A fresh ChromaDB copy of the 60 cards minus one animal's cards."""
    import build_vector_db

    collection = build_vector_db.build(
        persist_dir=persist_dir, collection_name="trace_missing_evidence"
    )
    collection.delete(where={"animal_label": label})
    return collection


# --- Running ---------------------------------------------------------------------------


def make_app(collection=None):
    import agent
    import retrieve

    if collection is None:
        return agent.build_graph()
    return agent.build_graph(
        search_fn=lambda q, k, label: retrieve.search(q, k, label, collection=collection)
    )


def run_case(case: TraceCase, image_path: str, app) -> dict:
    import agent

    run_id = uuid.uuid4()
    start = time.perf_counter()
    state = agent.run_agent(
        image_path,
        app,
        tags=["trace-case", case.name],
        metadata={
            "case": case.name,
            "true_label": case.true_label,
            "dataset_row": case.row,
            "story": case.story,
            "knowledge_base": f"without {case.remove_label} cards"
            if case.remove_label
            else "full (60 cards)",
        },
        run_id=run_id,
    )
    return {
        "case": case.name,
        "story": case.story,
        "image": image_path,
        "dataset_row": case.row,
        "true_label": case.true_label,
        "predicted_class": state.get("predicted_class"),
        "confidence": state.get("confidence"),
        "status": state["status"],
        "expected_status": case.expected_status,
        "path": state["steps"],
        "evidence": [d["record_id"] for d in state.get("evidence_docs", [])],
        "seconds": round(time.perf_counter() - start, 2),
        "run_id": str(run_id),
        "report": state["report"],
    }


def trace_links(
    results: list[dict], project: str, share: bool, wait_s: float = 60, client=None
) -> None:
    """Add each run's LangSmith link (and a public link with --share) to ``results``."""
    from langchain_core.tracers.langchain import wait_for_all_tracers
    from langsmith import Client

    wait_for_all_tracers()  # make sure every trace has been sent
    client = client or Client()
    for r in results:
        deadline = time.monotonic() + wait_s
        while True:  # LangSmith needs a few seconds to store a new run
            try:
                run = client.read_run(r["run_id"])
                r["trace_url"] = client.get_run_url(run=run, project_name=project)
                break
            except Exception as exc:
                wrong_key = is_key_problem(exc)
                if wrong_key or time.monotonic() > deadline:
                    r["trace_url"] = None
                    r["link_error"] = (
                        "LangSmith refused the key: no trace was saved (run --check)"
                        if wrong_key
                        else f"{type(exc).__name__}: could not read the run back"
                    )
                    break
                time.sleep(3)
        if share and r.get("trace_url"):
            try:
                r["public_url"] = client.share_run(r["run_id"])
            except Exception as exc:  # keep the private link and carry on
                r["share_error"] = f"{type(exc).__name__}: could not make a public link"


def write_summary(results: list[dict], project: str, md_path=TRACES_MD, json_path=TRACES_JSON):
    json_path.write_text(
        json.dumps([{k: v for k, v in r.items() if k != "report"} for r in results], indent=2)
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# LangSmith traces (Task 6)",
        "",
        f"Project: `{project}`. Recorded with `python src/record_traces.py` on "
        f"{time.strftime('%Y-%m-%d')}. Confidence threshold {CONFIDENCE_THRESHOLD}.",
        "",
        "| Case | Photo (dataset row, true animal) | Prediction | Status | Path | Trace |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        conf = "" if r["confidence"] is None else f" {r['confidence']:.1%}"
        link = r.get("public_url") or r.get("trace_url")
        link_text = f"[open]({link})" if link else f"run id `{r['run_id']}`"
        lines.append(
            f"| {r['case']} | row {r['dataset_row']}, {r['true_label']} | "
            f"{r['predicted_class']}{conf} | {r['status']} | "
            f"{len(r['path'])} steps | {link_text} |"
        )
    lines += ["", "## What each trace shows", ""]
    for r in results:
        lines += [
            f"### {r['case']}",
            "",
            r["story"],
            "",
            f"- Path: {' -> '.join(r['path'])}",
            f"- Evidence used: {', '.join(r['evidence']) or 'none'}",
            f"- Report: `results/sample_reports/trace_{r['case']}.md`",
            "",
        ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Record the three required LangSmith traces.")
    parser.add_argument("--dry-run", action="store_true", help="tracing off, no key needed")
    parser.add_argument("--share", action="store_true", help="also make public trace links")
    parser.add_argument("--check", action="store_true", help="only test the key, send nothing")
    args = parser.parse_args(argv)

    os.chdir(ROOT_DIR)  # photo paths in the reports are relative to the repo
    settings = tracing_settings()
    if args.dry_run:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    else:
        problem = check_ready_to_trace(settings)
        if problem:
            print(problem)
            return 2
        problem = check_connection()
        if problem:
            print(problem)
            return 2
        print(f"LangSmith accepted the key; tracing is on (project {settings['project']!r}).")
        if args.check:
            return 0

    check_cases_use_validation_rows()
    problem = check_inputs()
    if problem:
        print(problem)
        return 2
    images = export_images()
    SAMPLE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results, temp_dirs = [], []
    try:
        for case in CASES:
            collection = None
            if case.remove_label:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                temp_dirs.append(Path(tempfile.mkdtemp(prefix="kb_", dir=DATA_DIR)))
                collection = knowledge_base_without(case.remove_label, temp_dirs[-1])
            image = images[case.name].relative_to(ROOT_DIR).as_posix()
            result = run_case(case, image, make_app(collection))
            results.append(result)
            (SAMPLE_REPORTS_DIR / f"trace_{case.name}.md").write_text(
                result["report"], encoding="utf-8"
            )
            ok = "as expected" if result["status"] == case.expected_status else "UNEXPECTED"
            conf = result["confidence"]
            print(
                f"{case.name:17s} {result['predicted_class']} "
                f"{'unknown' if conf is None else f'{conf:.1%}'} -> {result['status']} "
                f"({ok}), {result['seconds']} s"
            )
    finally:
        if temp_dirs:  # let ChromaDB close its files first (Windows keeps open files)
            import gc

            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
            gc.collect()
        for d in temp_dirs:
            shutil.rmtree(d, ignore_errors=True)
            if d.exists():
                print(f"Could not delete the temporary folder {d}; it is safe to delete it.")

    if not args.dry_run:
        trace_links(results, settings["project"], args.share)
        write_summary(results, settings["project"])
        for r in results:
            print(f"{r['case']:17s} {r.get('public_url') or r.get('trace_url') or r['run_id']}")
        print(f"Links saved to {TRACES_MD.relative_to(ROOT_DIR).as_posix()}")
    return 0 if all(r["status"] == r["expected_status"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
