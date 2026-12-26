# What the end-to-end evaluation shows (Task 8)

Numbers come from `agent_eval.md` / `agent_eval.csv` (made by
`python src/evaluate_agent.py`). This page is written by hand, after looking at
the photos. "Row" is the photo's row number in the Animals-10 dataset; the
reports are in `sample_reports/`.

## Answers to the seven questions

| Question | Answer |
| --- | --- |
| Is the animal right? | 38 of 40 random test photos (95%). The sample is small (95% interval about 83% to 99%), so this agrees with 96.5% on the full test split. |
| Are the retrieved cards relevant? | All 210 cards used in the sample are about the animal in the photo, at a cosine distance of at most about 0.48. This is by design: the search only looks at the predicted animal's cards, so the 38 full reports repeat 10 different searches (search quality is measured in `retrieval_report.md`). So the cards are exactly as right as the prediction: for the 8 confident mistakes in the hard group, 0 of 42 cards fit the photo. |
| Are the reports complete? | 40 of 40. In the 38 full reports all five sections are filled and hold nothing but exact card texts on that topic, each with a correct reference. The reports without facts say why. |
| Does the workflow take the right turns? | 80 of 80 runs. The expected path is worked out separately from the confidence and the number of cards available. |
| Low confidence? | 2 sample photos fell below 0.84. Both guesses were wrong, and both reports said "uncertain" and gave no facts. In the hard group 12 of 20 mistakes were stopped this way. |
| Missing evidence? | 20 of 20 runs searched twice (the fallback) and then said there was not enough evidence, both with no cards and with one card (two are needed). |
| How long? | About 0.04 s per photo, 0.09 to 0.14 s with the fallback, about 2.6 s for the first photo (loading the models). 4-core CPU, LangSmith off. |

## Three successes

1. **A clear photo, the normal case.** Row 12455, an elephant side-on in a zoo.
   Elephant at 100.0%, five elephant cards, all five sections filled
   (`sample_elephant_row12455.md`).
2. **The agent knew that it did not know.** Row 1863, a small black-and-white
   cat seen from behind in snow. The model said Dog at 63.3%, with Cat second
   at 35.6%. That is below 0.84, so the agent skipped the search and wrote an
   "uncertain" report that lists Cat as the other guess. Without this check the
   reader would have received a page of dog facts (`sample_cat_row1863.md`).
3. **No facts rather than made-up facts.** Row 16461, two pictures side by side (a real sheep and a computer-drawn one), recognised at
   100.0%, with the sheep cards removed. The first search found nothing, the
   fallback found only other animals' cards, `check_evidence` rejected them and
   the report says there is not enough evidence. It did not borrow cow facts.
   (`trace_missing_evidence.md` is the same situation with another sheep.)

## Three failures

1. **Sure and wrong.** Row 9733, a white show poodle with a pompom haircut on
   grass. The model said Chicken at 100.0%. The report is complete, well
   referenced and entirely about chickens (`hard_dog_row9733.md`). *Probable
   reason:* a round, white, fluffy shape on thin legs on grass looks like a
   hen. *Limit:* the confidence check cannot catch this, because the confidence
   is high. A higher threshold would not help either.
2. **A photo that is not really of the animal.** Row 3852, a roast chicken leg
   with lemon and herbs, labelled Chicken in the dataset. The model said Spider at
   99.6% and the report describes spiders (`hard_chicken_row3852.md`). *Limit:*
   the model must always choose one of its 10 animals; it has no "none of
   these" answer, and an unusual photo does not always lower its confidence.
3. **The label itself is wrong.** Row 1435 is labelled Butterfly but shows a
   dragonfly. The model said Spider at 100.0% (`hard_butterfly_row1435.md`).
   Neither answer is right, because dragonfly is not one of the 10 classes.
   *Limit:* some of the counted "mistakes" are dataset noise, and again
   there is no "none of these" answer.

A milder one from the random sample: row 15831 shows a horse *and* a dog
running in snow. The label is Horse, the model said Dog at 59.9%. The agent
rightly called it uncertain, but it can only name one animal per photo.

## How a classification error travels through the system

The classifier is the first domino. The predicted name is used for the search
question and for the card filter, so:

- **Wrong and unsure (below 0.84):** the error stops at `check_prediction`. The
  reader sees "uncertain", the top three guesses and no facts.
- **Wrong and sure (0.84 or more):** nothing later can notice. The search finds
  good cards about the wrong animal, the evidence check passes, because it asks
  "do the cards fit the *prediction*?" and never "do they fit the *photo*?",
  and the report looks as good as a correct one. Only its fixed warning says
  that a confident answer can still be wrong.

How often? In `test_mistakes.csv`, 87 of the 122 mistakes on the full test
split (71%) are below 0.84 and would be stopped; 35 would become a full report
about the wrong animal, about 1% of the 3,534 test photos. None of the
40 sample photos was such a case.

## What could make it better (not done)

- A "none of these" option or an outlier check, for food photos and other animals.
- Asking a person to confirm the animal before the report is written.
- A second, different vision model: if the two disagree, say "uncertain".
- Cleaning wrong labels out of the dataset.

These would have to be tuned on training and validation photos, not on the
test photos looked at here.
