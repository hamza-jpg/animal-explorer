# End-to-end evaluation of the agent (Task 8)

Written by `python src/evaluate_agent.py` on 2026-12-26. Seed 42, confidence threshold 0.84, top-k 5, 4-core CPU, Python 3.13.18, PyTorch 2.14.1+cu130, LangSmith off. The discussion is in `agent_eval_analysis.md`.

Only the `sample` group (random test photos) says how good the agent is. `hard` holds known classifier mistakes; `no_cards` and `one_card` repeat confident sample photos with the predicted animal's cards taken out of a temporary knowledge base. Cards kept = cards that passed the evidence check; a no-evidence report prints none of them.

| Check | sample | hard | no_cards | one_card |
| --- | --- | --- | --- | --- |
| Photos (animals) | 40 (10) | 20 (10) | 10 (10) | 10 (10) |
| Animal right | 38 of 40 (95.0%) | 0 of 20 (0.0%) | 10 of 10 (100.0%) | 10 of 10 (100.0%) |
| Full reports, right animal | 38 | 0 | 0 | 0 |
| Full reports, **wrong** animal | 0 | 8 | 0 | 0 |
| Uncertain, guess was wrong | 2 | 12 | 0 | 0 |
| Uncertain, guess was right | 0 | 0 | 0 | 0 |
| No-evidence reports | 0 | 0 | 10 | 10 |
| Cards about the predicted animal | 210 of 210 (100.0%) | 42 of 42 (100.0%) | 0 of 0 | 10 of 10 (100.0%) |
| Cards about the animal in the photo | 210 of 210 (100.0%) | 0 of 42 (0.0%) | 0 of 0 | 10 of 10 (100.0%) |
| Correct path through the graph | 40 of 40 (100.0%) | 20 of 20 (100.0%) | 10 of 10 (100.0%) | 10 of 10 (100.0%) |
| Complete reports | 40 of 40 (100.0%) | 20 of 20 (100.0%) | 10 of 10 (100.0%) | 10 of 10 (100.0%) |
| Seconds per photo: mean / median / max | 0.04 / 0.04 / 0.06 | 0.03 / 0.02 / 0.05 | 0.09 / 0.09 / 0.11 | 0.14 / 0.14 / 0.16 |

First photo after starting the program: 2.6 s, because the model and the sentence embedder are loaded then. The times above are for photos after that.

## sample

| Row | True | Predicted | Confidence | Status | Cards kept | Path ok | Complete | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 34 | Butterfly | Butterfly | 100.0% | success | 6 | yes | yes | 0.06 |
| 201 | Butterfly | Butterfly | 100.0% | success | 6 | yes | yes | 0.05 |
| 1139 | Butterfly | Butterfly | 99.5% | success | 6 | yes | yes | 0.05 |
| 1312 | Butterfly | Butterfly | 100.0% | success | 6 | yes | yes | 0.05 |
| 1863 | Cat | **Dog** (wrong) | 63.3% | uncertain | 0 | yes | yes | 0.02 |
| 2006 | Cat | Cat | 91.0% | success | 5 | yes | yes | 0.03 |
| 2032 | Cat | Cat | 100.0% | success | 5 | yes | yes | 0.04 |
| 2103 | Cat | Cat | 100.0% | success | 5 | yes | yes | 0.03 |
| 3243 | Chicken | Chicken | 100.0% | success | 5 | yes | yes | 0.04 |
| 5109 | Chicken | Chicken | 100.0% | success | 5 | yes | yes | 0.04 |
| 5338 | Chicken | Chicken | 100.0% | success | 5 | yes | yes | 0.03 |
| 5344 | Chicken | Chicken | 100.0% | success | 5 | yes | yes | 0.03 |
| 5937 | Cow | Cow | 100.0% | success | 6 | yes | yes | 0.05 |
| 5949 | Cow | Cow | 100.0% | success | 6 | yes | yes | 0.05 |
| 6171 | Cow | Cow | 100.0% | success | 6 | yes | yes | 0.05 |
| 7273 | Cow | Cow | 100.0% | success | 6 | yes | yes | 0.05 |
| 8221 | Dog | Dog | 100.0% | success | 5 | yes | yes | 0.04 |
| 9039 | Dog | Dog | 100.0% | success | 5 | yes | yes | 0.04 |
| 9133 | Dog | Dog | 100.0% | success | 5 | yes | yes | 0.04 |
| 11075 | Dog | Dog | 100.0% | success | 5 | yes | yes | 0.04 |
| 12455 | Elephant | Elephant | 100.0% | success | 5 | yes | yes | 0.03 |
| 12753 | Elephant | Elephant | 100.0% | success | 5 | yes | yes | 0.05 |
| 13369 | Elephant | Elephant | 100.0% | success | 5 | yes | yes | 0.04 |
| 13439 | Elephant | Elephant | 100.0% | success | 5 | yes | yes | 0.04 |
| 15291 | Horse | Horse | 100.0% | success | 5 | yes | yes | 0.04 |
| 15666 | Horse | Horse | 98.9% | success | 5 | yes | yes | 0.04 |
| 15831 | Horse | **Dog** (wrong) | 59.9% | uncertain | 0 | yes | yes | 0.02 |
| 15874 | Horse | Horse | 100.0% | success | 5 | yes | yes | 0.04 |
| 16461 | Sheep | Sheep | 100.0% | success | 6 | yes | yes | 0.05 |
| 16758 | Sheep | Sheep | 86.8% | success | 6 | yes | yes | 0.06 |
| 16812 | Sheep | Sheep | 99.8% | success | 6 | yes | yes | 0.05 |
| 17053 | Sheep | Sheep | 100.0% | success | 6 | yes | yes | 0.05 |
| 17449 | Spider | Spider | 100.0% | success | 6 | yes | yes | 0.05 |
| 18500 | Spider | Spider | 100.0% | success | 6 | yes | yes | 0.05 |
| 19253 | Spider | Spider | 100.0% | success | 6 | yes | yes | 0.05 |
| 20356 | Spider | Spider | 100.0% | success | 6 | yes | yes | 0.04 |
| 22279 | Squirrel | Squirrel | 99.8% | success | 6 | yes | yes | 0.04 |
| 22500 | Squirrel | Squirrel | 100.0% | success | 6 | yes | yes | 0.04 |
| 22759 | Squirrel | Squirrel | 100.0% | success | 6 | yes | yes | 0.04 |
| 22964 | Squirrel | Squirrel | 100.0% | success | 6 | yes | yes | 0.04 |

## hard

| Row | True | Predicted | Confidence | Status | Cards kept | Path ok | Complete | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1435 | Butterfly | **Spider** (wrong) | 100.0% | success | 6 | yes | yes | 0.05 |
| 1468 | Butterfly | **Chicken** (wrong) | 42.3% | uncertain | 0 | yes | yes | 0.02 |
| 2430 | Cat | **Dog** (wrong) | 81.7% | uncertain | 0 | yes | yes | 0.02 |
| 2722 | Cat | **Cow** (wrong) | 44.8% | uncertain | 0 | yes | yes | 0.02 |
| 3852 | Chicken | **Spider** (wrong) | 99.6% | success | 6 | yes | yes | 0.04 |
| 3364 | Chicken | **Dog** (wrong) | 42.5% | uncertain | 0 | yes | yes | 0.02 |
| 6877 | Cow | **Chicken** (wrong) | 99.4% | success | 5 | yes | yes | 0.03 |
| 6638 | Cow | **Horse** (wrong) | 42.9% | uncertain | 0 | yes | yes | 0.02 |
| 9733 | Dog | **Chicken** (wrong) | 100.0% | success | 5 | yes | yes | 0.03 |
| 12401 | Dog | **Sheep** (wrong) | 52.8% | uncertain | 0 | yes | yes | 0.02 |
| 12969 | Elephant | **Chicken** (wrong) | 93.3% | success | 5 | yes | yes | 0.03 |
| 12470 | Elephant | **Squirrel** (wrong) | 20.7% | uncertain | 0 | yes | yes | 0.02 |
| 15230 | Horse | **Dog** (wrong) | 97.2% | success | 5 | yes | yes | 0.03 |
| 14109 | Horse | **Dog** (wrong) | 47.8% | uncertain | 0 | yes | yes | 0.02 |
| 17020 | Sheep | **Dog** (wrong) | 96.4% | success | 5 | yes | yes | 0.03 |
| 16657 | Sheep | **Cat** (wrong) | 36.1% | uncertain | 0 | yes | yes | 0.02 |
| 21343 | Spider | **Chicken** (wrong) | 79.5% | uncertain | 0 | yes | yes | 0.02 |
| 19153 | Spider | **Butterfly** (wrong) | 48.1% | uncertain | 0 | yes | yes | 0.02 |
| 23449 | Squirrel | **Dog** (wrong) | 93.3% | success | 5 | yes | yes | 0.03 |
| 23479 | Squirrel | **Dog** (wrong) | 53.0% | uncertain | 0 | yes | yes | 0.02 |

## no_cards

| Row | True | Predicted | Confidence | Status | Cards kept | Path ok | Complete | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 34 | Butterfly | Butterfly | 100.0% | no_evidence | 0 | yes | yes | 0.11 |
| 2006 | Cat | Cat | 91.0% | no_evidence | 0 | yes | yes | 0.09 |
| 3243 | Chicken | Chicken | 100.0% | no_evidence | 0 | yes | yes | 0.09 |
| 5937 | Cow | Cow | 100.0% | no_evidence | 0 | yes | yes | 0.09 |
| 8221 | Dog | Dog | 100.0% | no_evidence | 0 | yes | yes | 0.09 |
| 12455 | Elephant | Elephant | 100.0% | no_evidence | 0 | yes | yes | 0.09 |
| 15291 | Horse | Horse | 100.0% | no_evidence | 0 | yes | yes | 0.09 |
| 16461 | Sheep | Sheep | 100.0% | no_evidence | 0 | yes | yes | 0.08 |
| 17449 | Spider | Spider | 100.0% | no_evidence | 0 | yes | yes | 0.09 |
| 22279 | Squirrel | Squirrel | 99.8% | no_evidence | 0 | yes | yes | 0.09 |

## one_card

| Row | True | Predicted | Confidence | Status | Cards kept | Path ok | Complete | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 34 | Butterfly | Butterfly | 100.0% | no_evidence | 1 | yes | yes | 0.11 |
| 2006 | Cat | Cat | 91.0% | no_evidence | 1 | yes | yes | 0.16 |
| 3243 | Chicken | Chicken | 100.0% | no_evidence | 1 | yes | yes | 0.14 |
| 5937 | Cow | Cow | 100.0% | no_evidence | 1 | yes | yes | 0.12 |
| 8221 | Dog | Dog | 100.0% | no_evidence | 1 | yes | yes | 0.14 |
| 12455 | Elephant | Elephant | 100.0% | no_evidence | 1 | yes | yes | 0.11 |
| 15291 | Horse | Horse | 100.0% | no_evidence | 1 | yes | yes | 0.14 |
| 16461 | Sheep | Sheep | 100.0% | no_evidence | 1 | yes | yes | 0.15 |
| 17449 | Spider | Spider | 100.0% | no_evidence | 1 | yes | yes | 0.14 |
| 22279 | Squirrel | Squirrel | 99.8% | no_evidence | 1 | yes | yes | 0.15 |
