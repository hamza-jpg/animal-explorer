# Animal Explorer report: Sheep

Image: `data/agent_eval_images/test_row12401.jpg`

## Animal identification

- Predicted animal: **Sheep** (uncertain, may be wrong)
- Classification confidence: 52.7% (threshold 84.0%)
- Top 3 guesses: Sheep 52.7%, Cow 27.5%, Dog 12.1%

## Retrieved animal information

_Not retrieved: the prediction is uncertain, and facts about a wrong guess would be confidently wrong._

## Evidence

_No knowledge-base passages were used._

## System information

- Classification status: uncertain (52.7% < threshold 84.0%)
- Retrieval status: skipped (no search for an uncertain or failed classification)
- Report status: uncertain
- Workflow path: classify_image -> check_prediction -> generate_report -> finish
- Warnings:
  - Low confidence: Sheep may be wrong (other guesses: Cow 27.5%, Dog 12.1%). No facts are given, because they could describe the wrong animal. Try a clearer photo with one animal.
