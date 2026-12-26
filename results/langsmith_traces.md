# LangSmith traces (Task 6)

Project: `animal-explorer`. Recorded with `python src/record_traces.py` on 2026-12-26. Confidence threshold 0.84.

| Case | Photo (dataset row, true animal) | Prediction | Status | Path | Trace |
| --- | --- | --- | --- | --- | --- |
| success | row 1631, Cat | Cat 100.0% | success | 6 steps | [open](https://aws.smith.langchain.com/public/768b9a1c-ead2-4c52-9581-b1e8e37711e8/r) |
| uncertain | row 17376, Sheep | Cow 43.8% | uncertain | 4 steps | [open](https://aws.smith.langchain.com/public/051967cc-ae4a-445a-b481-2397ac0d76f9/r) |
| missing_evidence | row 16404, Sheep | Sheep 100.0% | no_evidence | 8 steps | [open](https://aws.smith.langchain.com/public/e2608b37-af92-479a-bfdf-ba0f2cc9cb27/r) |

## What each trace shows

### success

Clear photo of a cat: confident prediction, enough evidence, full report.

- Path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Evidence used: KB-02-01, KB-02-03, KB-02-02, KB-02-05, KB-02-04
- Report: `results/sample_reports/trace_success.md`

### uncertain

A distant flock of sheep: the model's best guess (Cow) is below the threshold, so the agent says it is unsure and gives no facts. The guess is also wrong.

- Path: classify_image -> check_prediction -> generate_report -> finish
- Evidence used: none
- Report: `results/sample_reports/trace_uncertain.md`

### missing_evidence

Clear photo of a sheep, searched in a temporary knowledge base without the Sheep cards: two searches find nothing that fits, so the report gives no facts.

- Path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> retrieve_information -> check_evidence -> generate_report -> finish
- Evidence used: none
- Report: `results/sample_reports/trace_missing_evidence.md`

## Screenshots

Added by hand; running `record_traces.py` again rewrites this file without this section.

- [success](langsmith_screenshots/trace_success.png)
- [uncertain](langsmith_screenshots/trace_uncertain.png)
- [missing_evidence](langsmith_screenshots/trace_missing_evidence.png)
