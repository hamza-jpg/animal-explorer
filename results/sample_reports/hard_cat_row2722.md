# Animal Explorer report: Cow

Image: `data/agent_eval_images/test_row2722.jpg`

## Animal identification

- Predicted animal: **Cow** (uncertain, may be wrong)
- Classification confidence: 44.8% (threshold 84.0%)
- Top 3 guesses: Cow 44.8%, Dog 30.1%, Cat 17.2%

## Retrieved animal information

_Not retrieved: the prediction is uncertain, and facts about a wrong guess would be confidently wrong._

## Evidence

_No knowledge-base passages were used._

## System information

- Classification status: uncertain (44.8% < threshold 84.0%)
- Retrieval status: skipped (no search for an uncertain or failed classification)
- Report status: uncertain
- Workflow path: classify_image -> check_prediction -> generate_report -> finish
- Warnings:
  - Low confidence: Cow may be wrong (other guesses: Dog 30.1%, Cat 17.2%). No facts are given, because they could describe the wrong animal. Try a clearer photo with one animal.
