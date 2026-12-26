# Animal Explorer report: Chicken

Image: `data/agent_eval_images/test_row21343.jpg`

## Animal identification

- Predicted animal: **Chicken** (uncertain, may be wrong)
- Classification confidence: 79.5% (threshold 84.0%)
- Top 3 guesses: Chicken 79.5%, Cat 10.3%, Dog 6.9%

## Retrieved animal information

_Not retrieved: the prediction is uncertain, and facts about a wrong guess would be confidently wrong._

## Evidence

_No knowledge-base passages were used._

## System information

- Classification status: uncertain (79.5% < threshold 84.0%)
- Retrieval status: skipped (no search for an uncertain or failed classification)
- Report status: uncertain
- Workflow path: classify_image -> check_prediction -> generate_report -> finish
- Warnings:
  - Low confidence: Chicken may be wrong (other guesses: Cat 10.3%, Dog 6.9%). No facts are given, because they could describe the wrong animal. Try a clearer photo with one animal.
