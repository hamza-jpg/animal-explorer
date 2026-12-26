# Animal Explorer report: Dog

Image: `data/agent_eval_images/test_row2430.jpg`

## Animal identification

- Predicted animal: **Dog** (uncertain, may be wrong)
- Classification confidence: 81.7% (threshold 84.0%)
- Top 3 guesses: Dog 81.7%, Cat 18.0%, Sheep 0.2%

## Retrieved animal information

_Not retrieved: the prediction is uncertain, and facts about a wrong guess would be confidently wrong._

## Evidence

_No knowledge-base passages were used._

## System information

- Classification status: uncertain (81.7% < threshold 84.0%)
- Retrieval status: skipped (no search for an uncertain or failed classification)
- Report status: uncertain
- Workflow path: classify_image -> check_prediction -> generate_report -> finish
- Warnings:
  - Low confidence: Dog may be wrong (other guesses: Cat 18.0%, Sheep 0.2%). No facts are given, because they could describe the wrong animal. Try a clearer photo with one animal.
