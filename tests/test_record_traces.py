"""Checks for src/record_traces.py: safe key handling, validation-only photos, outputs.

Nothing here talks to LangSmith or loads the real model.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

import record_traces as rt
from config import ROOT_DIR

FAKE_KEY = "lsv2_pt_not_a_real_key_0123456789"
KEY_PATTERN = re.compile(r"lsv2_(pt|sk)_[A-Za-z0-9_]{20,}")


def test_three_required_cases_are_defined():
    assert [c.expected_status for c in rt.CASES] == ["success", "uncertain", "no_evidence"]
    assert rt.CASES[2].remove_label == rt.CASES[2].true_label  # its own cards are removed


def test_trace_photos_are_validation_rows_never_test():
    rt.check_cases_use_validation_rows()  # reads the committed results/split.csv
    bad = rt.TraceCase("x", rt.CASES[0].row, "Dog", "success", "")
    with pytest.raises(ValueError):
        rt.check_cases_use_validation_rows(cases=[bad])


def test_uncertain_case_really_was_below_the_threshold_on_validation():
    import pandas as pd

    from config import CONFIDENCE_THRESHOLD

    preds = pd.read_csv(ROOT_DIR / "results/val_predictions.csv").set_index("index")
    for case in rt.CASES:
        conf = preds.loc[case.row, "confidence"]
        if case.expected_status == "uncertain":
            assert conf < CONFIDENCE_THRESHOLD
        else:
            assert (
                conf >= CONFIDENCE_THRESHOLD and preds.loc[case.row, "predicted"] == case.true_label
            )


@pytest.mark.parametrize(
    ("env", "problem"),
    [
        ({}, "No LangSmith key"),
        ({"LANGSMITH_API_KEY": "your-langsmith-api-key"}, "No LangSmith key"),  # the placeholder
        ({"LANGSMITH_API_KEY": FAKE_KEY}, "LANGSMITH_TRACING"),
        ({"LANGSMITH_API_KEY": FAKE_KEY, "LANGSMITH_TRACING": "true"}, None),
    ],
)
def test_ready_check_and_settings_never_hold_the_key(monkeypatch, env, problem):
    for name in (
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    settings = rt.tracing_settings()
    assert FAKE_KEY not in json.dumps(settings)
    result = rt.check_ready_to_trace(settings)
    assert result is None if problem is None else problem in result


def test_without_a_key_the_script_stops_before_doing_anything(monkeypatch, capsys):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.chdir(ROOT_DIR)  # main() changes into the repo folder
    monkeypatch.setattr(rt, "export_images", lambda *a, **k: pytest.fail("should not run"))
    assert rt.main([]) == 2
    assert "No LangSmith key" in capsys.readouterr().out


def test_export_images_copies_the_original_bytes(tmp_path):
    class FakeDataset:
        def __getitem__(self, row):
            return {"image": {"bytes": f"jpeg-{row}".encode()}}

    paths = rt.export_images(out_dir=tmp_path, dataset=FakeDataset())
    for case in rt.CASES:
        assert paths[case.name].read_bytes() == f"jpeg-{case.row}".encode()
    # already there: not read again
    assert rt.export_images(out_dir=tmp_path, dataset=object()) == paths


def test_summary_lists_every_case_with_its_link(tmp_path):
    results = [
        {
            "case": c.name,
            "story": c.story,
            "dataset_row": c.row,
            "true_label": c.true_label,
            "predicted_class": "Cat",
            "confidence": 0.9,
            "status": c.expected_status,
            "path": ["classify_image", "finish"],
            "evidence": [],
            "run_id": f"id-{c.name}",
            "trace_url": f"https://smith.langchain.com/r/{c.name}",
            "report": "# report",
        }
        for c in rt.CASES
    ]
    results[0]["public_url"] = "https://smith.langchain.com/public/abc/r"
    md, js = tmp_path / "t.md", tmp_path / "t.json"
    rt.write_summary(results, "animal-explorer", md_path=md, json_path=js)
    text = md.read_text()
    assert "https://smith.langchain.com/public/abc/r" in text  # public link preferred
    assert all(c.name in text for c in rt.CASES)
    saved = json.loads(js.read_text())
    assert len(saved) == 3 and "report" not in saved[0]


def test_env_file_is_ignored_and_never_committed():
    ignored = (ROOT_DIR / ".gitignore").read_text().splitlines()
    assert ".env" in ignored
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.split()
    assert ".env" not in tracked
    assert "data/trace_images" not in " ".join(tracked)


def test_no_langsmith_key_is_written_in_the_repo():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout.split()
    for name in tracked:
        path = Path(ROOT_DIR, name)
        if path.suffix in {".py", ".md", ".json", ".txt", ".example", ".yml", ".toml", ".jsonl"}:
            text = path.read_text(errors="ignore")
            if path.name != "test_record_traces.py":
                assert not KEY_PATTERN.search(text), f"something like a LangSmith key in {name}"


def test_dry_run_turns_tracing_off(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT_DIR)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    seen = []
    monkeypatch.setattr(rt, "check_inputs", lambda: None)
    monkeypatch.setattr(rt, "export_images", lambda: {c.name: ROOT_DIR / "x.jpg" for c in rt.CASES})
    monkeypatch.setattr(rt, "knowledge_base_without", lambda label, d: object())
    monkeypatch.setattr(rt, "make_app", lambda collection=None: None)
    monkeypatch.setattr(rt, "SAMPLE_REPORTS_DIR", tmp_path)
    monkeypatch.setattr(rt, "DATA_DIR", tmp_path / "data")  # missing, as on a fresh clone

    def fake_run(case, image, app):
        seen.append(os.environ["LANGSMITH_TRACING"])
        return {
            "status": case.expected_status,
            "expected_status": case.expected_status,
            "predicted_class": None,
            "confidence": None,
            "seconds": 0,
            "report": "r",
        }

    monkeypatch.setattr(rt, "run_case", fake_run)
    monkeypatch.setattr(rt, "trace_links", lambda *a, **k: pytest.fail("no LangSmith in dry run"))
    assert rt.main(["--dry-run"]) == 0
    assert seen == ["false"] * 3


class FakeLinkClient:
    def __init__(self, read_error=None, share_error=None):
        self.read_error, self.share_error, self.reads = read_error, share_error, 0

    def read_run(self, run_id):
        self.reads += 1
        if self.read_error:
            raise self.read_error
        return run_id

    def get_run_url(self, run, project_name):
        return f"https://smith.langchain.com/{project_name}/{run}"

    def share_run(self, run_id):
        if self.share_error:
            raise self.share_error
        return f"https://smith.langchain.com/public/{run_id}"


def test_trace_links_private_and_public():
    results = [{"run_id": "a"}, {"run_id": "b"}]
    rt.trace_links(results, "p", share=True, client=FakeLinkClient())
    assert results[0] == {
        "run_id": "a",
        "trace_url": "https://smith.langchain.com/p/a",
        "public_url": "https://smith.langchain.com/public/a",
    }


def test_trace_links_survive_a_failed_share_and_stop_at_once_on_a_wrong_key():
    from langsmith.utils import LangSmithAuthError

    results = [{"run_id": "a"}]
    rt.trace_links(results, "p", share=True, client=FakeLinkClient(share_error=RuntimeError()))
    assert results[0]["trace_url"] and "share_error" in results[0]
    client = FakeLinkClient(read_error=LangSmithAuthError("401"))
    results = [{"run_id": "a"}]
    rt.trace_links(results, "p", share=False, wait_s=60, client=client)
    assert client.reads == 1 and "refused the key" in results[0]["link_error"]


class FakeProjectsClient:
    def __init__(self, error=None):
        self.error = error

    def list_projects(self, limit):
        if self.error:
            raise self.error
        return iter([])


def test_connection_check_explains_a_refused_key():
    from langsmith.utils import LangSmithAuthError, LangSmithError

    assert rt.check_connection(FakeProjectsClient()) is None
    for error in (LangSmithAuthError("401"), LangSmithError("403 Client Error: Forbidden")):
        message = rt.check_connection(FakeProjectsClient(error))
        assert "aws.api.smith.langchain.com" in message and "LANGSMITH_WORKSPACE_ID" in message
    assert "internet" in rt.check_connection(FakeProjectsClient(ConnectionError()))


def test_a_403_stops_link_gathering_at_once():
    from langsmith.utils import LangSmithError

    client = FakeLinkClient(read_error=LangSmithError("403 Client Error: Forbidden"))
    results = [{"run_id": "a"}]
    rt.trace_links(results, "p", share=True, wait_s=60, client=client)
    assert client.reads == 1 and "refused the key" in results[0]["link_error"]


def test_a_refused_key_stops_before_any_run(monkeypatch, capsys):
    monkeypatch.chdir(ROOT_DIR)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", FAKE_KEY)
    monkeypatch.setattr(rt, "check_connection", lambda: "LangSmith did not accept the key")
    monkeypatch.setattr(rt, "export_images", lambda *a, **k: pytest.fail("should not run"))
    assert rt.main(["--share"]) == 2
    assert "did not accept" in capsys.readouterr().out
