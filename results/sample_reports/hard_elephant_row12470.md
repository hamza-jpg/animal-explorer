# Animal Explorer report: Squirrel

Image: `data/agent_eval_images/test_row12470.jpg`

## Animal identification

- Predicted animal: **Squirrel** (uncertain, may be wrong)
- Classification confidence: 20.7% (threshold 84.0%)
- Top 3 guesses: Squirrel 20.7%, Sheep 20.3%, Horse 19.4%

## Retrieved animal information

_Not retrieved: the prediction is uncertain, and facts about a wrong guess would be confidently wrong._

## Evidence

_No knowledge-base passages were used._

## System information

- Classification status: uncertain (20.7% < threshold 84.0%)
- Retrieval status: skipped (no search for an uncertain or failed classification)
- Report status: uncertain
- Workflow path: classify_image -> check_prediction -> generate_report -> finish
- Warnings:
  - Low confidence: Squirrel may be wrong (other guesses: Sheep 20.3%, Horse 19.4%). No facts are given, because they could describe the wrong animal. Try a clearer photo with one animal.
