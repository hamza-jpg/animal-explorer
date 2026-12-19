"""Checks for src/record_traces.py: safe key handling, validation-only photos, outputs.

Nothing here talks to LangSmith or loads the real model.
"""

import json
import subprocess
from pathlib import Path

import pytest

import record_traces as rt
from config import ROOT_DIR

FAKE_KEY = "lsv2_pt_not_a_real_key_0123456789"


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
                assert "lsv2_" not in text, f"something like a LangSmith key in {name}"
