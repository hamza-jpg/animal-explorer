# Animal Explorer report: Butterfly

Image: `data/agent_eval_images/test_row19153.jpg`

## Animal identification

- Predicted animal: **Butterfly** (uncertain, may be wrong)
- Classification confidence: 48.1% (threshold 84.0%)
- Top 3 guesses: Butterfly 48.1%, Spider 43.2%, Horse 4.9%

## Retrieved animal information

_Not retrieved: the prediction is uncertain, and facts about a wrong guess would be confidently wrong._

## Evidence

_No knowledge-base passages were used._

## System information

- Classification status: uncertain (48.1% < threshold 84.0%)
- Retrieval status: skipped (no search for an uncertain or failed classification)
- Report status: uncertain
- Workflow path: classify_image -> check_prediction -> generate_report -> finish
- Warnings:
  - Low confidence: Butterfly may be wrong (other guesses: Spider 43.2%, Horse 4.9%). No facts are given, because they could describe the wrong animal. Try a clearer photo with one animal.
