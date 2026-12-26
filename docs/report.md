---
title: "Animal Explorer: Vision Classification, RAG and a LangGraph Agent"
lang: en
---

<p class="byline">CSE 3123 Mathematical Methods in Artificial Intelligence, homework report<br>
Mehmet Hamza Öğretmiş (GitHub: hamza-jpg) · 26 December 2026<br>
Code: <a href="https://github.com/hamza-jpg/animal-explorer">github.com/hamza-jpg/animal-explorer</a></p>

## 1. Summary

Animal Explorer takes a photo, decides which of ten animals it shows, looks up facts about that animal in a small knowledge base and writes a report in which every fact points to its source. It has three parts: a fine-tuned ResNet18 classifier, a ChromaDB vector database searched with sentence embeddings, and a LangGraph agent that connects them and decides what to do when something is uncertain or missing. LangSmith records what the agent did.

| Result | Value |
| --- | --- |
| Test accuracy (3,534 photos, scored once) | 96.5% |
| Test macro F1 | 0.960 |
| Retrieval hit rate on 20 hand-written questions, top-3 and top-5 | 1.00 |
| Confidence threshold, chosen on validation | 0.84 |
| End-to-end test, 40 random test photos (4 per animal) | 38 right, 2 flagged as uncertain, no report about a wrong animal |

No paid API is used. The classifier, the embeddings, the search and the report writer all run locally. The report text comes from a Python template, not from a language model.

## 2. Data and reproducibility

The dataset is Rapidata/Animals-10 from Hugging Face: 23,554 photos in 10 classes, downloaded at a fixed revision. The classes are uneven. Dog has 4,811 photos and Elephant has 1,037, which is why macro F1 is used to choose the model: it gives every animal the same weight.

The split is stratified with `random_state=42`. First 70% is taken for training, then the remaining 30% is cut in half.

| Split | Photos | Used for |
| --- | --- | --- |
| Training | 16,487 (70%) | Fitting the weights, with augmentation |
| Validation | 3,533 (15%) | Choosing the epoch and the confidence threshold |
| Test | 3,534 (15%) | Final evaluation only |

The split is saved in `results/split.csv`. Automated tests check that it has the right proportions, that the classes stay balanced across the splits, and that no image row is in two splits. The training code cannot open the test rows by accident: asking for them raises an error unless a special flag is given, and the evaluation script refuses to score the full test set a second time unless it is forced.

Seed 42 is set for Python, NumPy, PyTorch, CUDA and the data loaders, and package versions are pinned. The same seed can still give slightly different results on other hardware.

**Environment of the training run:** 4-core CPU without a GPU, Linux, Python 3.13.18, PyTorch 2.14.1, torchvision 0.29.2.

## 3. Image classification

### 3.1 Model and training

ResNet18 pretrained on ImageNet was chosen because it is small enough to train on a CPU and simple to explain. Its last layer was replaced by a new one with 10 outputs. The new layer learns faster than the pretrained layers, so that what the network already knows is changed only gently.

| Setting | Value |
| --- | --- |
| Input | 224 × 224, ImageNet normalisation |
| Augmentation (training only) | Random resized crop, horizontal flip, light colour jitter |
| Optimizer | AdamW, learning rate 1e-3 (head) and 1e-4 (backbone), weight decay 1e-4 |
| Loss, batch size, epochs | Cross-entropy, 32, 8 |
| Saved checkpoint | Epoch with the best validation macro F1 |
| Training time | 81.5 minutes |
| Trained model | `models/best_model.pt` in the repository |

![Figure 1. Training and validation curves.](../results/training_curves.png)

The first epoch already reached 95.4% validation accuracy, because the ImageNet weights already contain useful animal features. The best epoch was 6. After it, validation loss rose from 0.111 to 0.165 and 0.180 while training loss stayed low, which is overfitting. Saving the best epoch instead of the last one avoids most of that harm.

### 3.2 Training, validation and test compared

| | Training | Validation | Test |
| --- | --- | --- | --- |
| Accuracy | 98.4% | 96.6% | 96.5% |
| Macro F1 | not logged | 0.961 | 0.960 |
| Loss | 0.048 | 0.111 | 0.117 |

Training accuracy is highest because the model learned from those photos. It is also only approximate, since it is measured on augmented photos while the weights are still changing. Validation photos were never used for learning, but they were used to pick the epoch, so that score can be slightly optimistic. The test photos played no part in any earlier choice, which makes the test score the fairest estimate for new photos from the same dataset. Validation and test are almost equal, so choosing the epoch on validation did not noticeably inflate the score.

### 3.3 Test results

Macro precision is 0.966, macro recall 0.954 and macro F1 0.960. The model got 3,412 of 3,534 photos right and 122 wrong.

| Animal | Precision | Recall | F1 | Photos |
| --- | --- | --- | --- | --- |
| Butterfly | 0.987 | 0.934 | 0.960 | 241 |
| Cat | 0.940 | 0.950 | 0.945 | 180 |
| Chicken | 0.978 | 0.973 | 0.975 | 449 |
| Cow | 0.918 | 0.948 | 0.933 | 270 |
| Dog | 0.958 | 0.975 | 0.966 | 722 |
| Elephant | 0.986 | 0.910 | 0.946 | 155 |
| Horse | 0.967 | 0.979 | 0.973 | 390 |
| Sheep | 0.969 | 0.908 | 0.937 | 206 |
| Spider | 0.971 | 0.992 | 0.982 | 651 |
| Squirrel | 0.985 | 0.974 | 0.980 | 270 |

![Figure 2. Confusion matrix on the test split.](../results/confusion_matrix.png){.wide}

The most common mistakes are butterfly called spider (12), sheep called cow (10) and cow called horse (7). A likely reason is that these pairs share shapes or backgrounds, such as thin legs on a flower or four-legged animals on grass, but this was not tested separately. Cow has the lowest precision. Sheep and Elephant have the lowest recall, and they are also among the smaller classes.

## 4. Knowledge base and retrieval

The provided JSONL file has 60 passages, six topics for each animal. Only this file is indexed, because the TXT and PDF versions hold the same content. Each passage is embedded with `all-MiniLM-L6-v2` (384 numbers per passage) and stored in a persistent ChromaDB collection with its record ID, animal, topic and sources. Search uses cosine distance, where 0 means the closest possible match.

When the agent searches for a predicted animal, only that animal's passages are considered. Facts about a different animal can therefore not slip in.

Two values of top-k were compared, using the 10 class names and 20 hand-written questions that never name the animal.

| Measure | top-k = 3 | top-k = 5 |
| --- | --- | --- |
| Class name with filter: topics covered, of 6 | 3 | 5 |
| Questions: right passage found (hit rate) | 1.00 | 1.00 |
| Questions: mean reciprocal rank | 0.867 | 0.867 |
| Questions: share of passages about the right animal | 0.667 | 0.580 |

For open questions, k = 3 is better: the right passage is always in the top 3, so k = 5 finds no new answers, and 22 of its 40 extra passages are about other animals. For a report, k = 5 is better, because the filter removes the noise and two more topics are covered. The agent uses k = 5 with the filter. The questions were written after reading the passages, so they are easier than real user questions would be.

## 5. The LangGraph agent

![Figure 3. The compiled workflow, exported from LangGraph.](../results/langgraph_workflow.png){.tall}

The agent is a LangGraph `StateGraph` with the six required nodes. A shared state carries the image path, prediction, confidence, retrieved passages, evidence result, report, status, errors and the path taken.

**Confidence check.** If the confidence is at least 0.84, the agent looks up facts. Otherwise it skips the search and writes an "uncertain" report with its top three guesses and no facts, because facts about a wrong guess would mislead the reader.

**Evidence check.** The agent needs at least two passages that are about the predicted animal and within a cosine distance of 0.6. If there are too few, it searches once more in a different way, with one short question per topic and no label filter. If that also fails, it writes a report that says there was not enough evidence.

**No endless loops.** The search can run at most twice, and LangGraph stops any run after 12 steps. The longest real path takes 8. No checkpointer is used, so nothing is kept between runs.

**Choosing the threshold.** The threshold was picked on the validation photos only. The rule was to flag at most 5% of photos and, within that limit, to best separate wrong answers from right ones (Youden's J). At 0.84 the agent flags 4.9% of validation photos, catches 74 of the 120 mistakes and also flags 98 correct answers. Of the answers it is confident about, 98.6% are right.

## 6. Reports

Each report has the predicted animal and confidence, five fact sections (general description, habitat, diet, behaviour, interesting facts), an evidence table and system information with warnings. Every fact is copied word for word from a passage and carries a number such as [2] that leads to the record ID, distance and sources in the evidence table. Since no language model writes the text, the report cannot invent facts.

Five passages do not always cover all five sections, so after a successful search the agent fills an empty section with that animal's own passage for the topic. With the provided knowledge base all ten animals get complete reports.

## 7. LangSmith tracing

Each run is saved in LangSmith as a tree that shows the nodes in order, the probability of every class, the search question and the passages found, both routing decisions, and the final report. The three required cases were recorded with validation photos:

| Case | What happened | Trace |
| ------ | ------------------ | --- |
| Success | Cat, 100.0% confident, 5 passages, full report | [open](https://aws.smith.langchain.com/public/768b9a1c-ead2-4c52-9581-b1e8e37711e8/r) |
| Uncertain and wrong | A flock of sheep called Cow at 43.8%, so no facts were given | [open](https://aws.smith.langchain.com/public/051967cc-ae4a-445a-b481-2397ac0d76f9/r) |
| Missing evidence | Sheep, 100.0% confident, but the sheep passages were removed: two searches, no facts given | [open](https://aws.smith.langchain.com/public/e2608b37-af92-479a-bfdf-ba0f2cc9cb27/r) |

In the missing-evidence case the passages were removed on purpose from a temporary copy, because with the full knowledge base every animal has evidence. The API key is kept in a local file that is never committed.

![Figure 4. Success: every step ran once, and 5 passages about the cat were found.](../results/langsmith_screenshots/trace_success.png)

![Figure 5. Uncertain: the run goes from the confidence check to the report, with no search.](../results/langsmith_screenshots/trace_uncertain.png)

![Figure 6. Missing evidence: the search runs twice, and no passage about sheep fits.](../results/langsmith_screenshots/trace_missing_evidence.png)

**What the traces showed.**

- **Where the time goes.** The first run took 11.09 s, of which 4.28 s was in the classifier and 6.74 s in the search. The next two runs took 0.04 s and 0.16 s. The likely reason is that the models are loaded during the first run.
- **Where a mistake starts.** In the uncertain case, Sheep was the classifier's second guess at 33.5%, and no search ran. The mistake came from the classifier, not from the search.
- **That the fallback works and stops.** In the missing-evidence case, the second search returned 5 passages, but none were about sheep. The agent rejected them and gave up after attempt 2 of 2.

## 8. End-to-end evaluation

The whole agent was run on real photos with the trained model and the real ChromaDB. A script compared each run with the path and report it should have produced.

- **Random sample:** 40 test photos, 4 per animal, drawn with seed 42. Only this group is a fair score.
- **Known mistakes:** 20 test photos that the classifier gets wrong, two per animal, chosen to study failures. This group is not a score.
- **Missing evidence:** 10 confident sample photos, one per animal, run twice: with none of the animal's passages, and with only one.

| Check | Random sample (40) | Known mistakes (20) | Missing evidence (20 runs) |
| --------- | ----- | ----- | ----- |
| Animal right | 38 (95%) | 0 | 20 |
| Full report, right animal | 38 | 0 | 0 |
| Full report, wrong animal | 0 | 8 | 0 |
| Uncertain report | 2 (both guesses wrong) | 12 | 0 |
| No-evidence report | 0 | 0 | 20 |
| Correct workflow path | 40 | 20 | 20 |
| Complete report | 40 | 20 | 20 |

**Classification.** 95% on 40 photos agrees with 96.5% on the full test split, but the sample is small: its 95% interval is about 83% to 99%.

**Relevance of passages.** All 210 passages used in the sample were about the animal in the photo. This is weak evidence about search quality, because the search only looks at the predicted animal's passages, and the 38 reports repeat just 10 different searches. It mostly shows that the predictions were right. Section 4 is the better test of the search.

**Missing evidence.** All 20 runs searched a second time and then reported that there was not enough evidence.

**Time.** A photo took about 0.04 s, or 0.09 to 0.14 s on average when the second search was needed. The first photo took 2.6 s because the models are loaded then. This was on a 4-core CPU with LangSmith turned off.

### Three successes

1. **A normal case.** An elephant seen from the side (row 12455) was recognised at 100.0%, and all five sections were filled.
2. **Knowing when it does not know.** A cat seen from behind in snow (row 1863) was called Dog at 63.3%. That is below the threshold, so the report said "uncertain", listed Cat as the second guess and gave no dog facts.
3. **No invented facts.** A sheep photo (row 16461) was run with the sheep passages removed. The second search found only other animals' passages, the evidence check rejected them, and the report gave no facts.

### Three failures

1. **Sure and wrong.** A white show poodle on grass (row 9733) was called Chicken at 100.0%, and the report is a complete, well-sourced text about chickens. Its round, fluffy shape on thin legs may be the reason. A higher threshold would not catch this.
2. **An unusual photo.** A roast chicken leg (row 3852), labelled Chicken, was called Spider at 99.6%. The model has no "none of these" answer.
3. **A wrong label.** A photo labelled Butterfly (row 1435) actually shows a dragonfly, and the model said Spider at 100.0%. Dragonfly is not one of the ten classes, so no answer could be right. Some counted mistakes are therefore errors in the dataset.

### How a classification error spreads

The classifier runs first, so everything after it depends on its answer. There are two cases.

- **Wrong and unsure (below 0.84).** The agent stops before the search. The reader sees a warning and the top guesses, and no wrong facts.
- **Wrong and confident.** The search works perfectly, but for the wrong animal. The evidence check passes, because it compares the passages with the predicted animal and has no way of knowing the true one. The result is a complete, well-sourced report about the wrong animal.

The second case is the most serious weakness of the system. Of the 122 mistakes in the full test evaluation, 35 had a confidence of 0.84 or more, and 7 of those were at 0.99 or more. That is about 1% of all test photos. The other 87 would have been flagged as uncertain. These counts were read from the saved test mistakes and were not used to change the threshold.

## 9. Limitations

- **Only ten animals.** A photo of anything else is still forced into one of the ten classes, and the confidence can still be high, as the roast chicken and the dragonfly show.
- **Confidence is not proof.** Some wrong answers are close to 100% confident, and no threshold can catch those.
- **One label per photo.** A sample photo with both a horse and a dog could only get one name. It was flagged as uncertain.
- **Small tests.** The knowledge base has 60 passages, the retrieval test 20 questions and the end-to-end sample 40 photos.
- **One training run.** Only one model and one set of hyperparameters were trained, with one seed, so the effect of other choices is unknown.
- **Possible near-duplicates.** No two of the 23,554 image files are identical, but very similar photos were not searched for. If they exist in different splits, the test score is slightly optimistic.

**Possible improvements**, not tried here: a "none of these" answer, asking a person to confirm the animal, a second vision model to compare with, and removing wrong labels from the dataset.

## 10. Lessons learned

- A pretrained model does most of the work. One epoch was enough for 95% validation accuracy, and training longer started to hurt.
- The best top-k depends on the task. The same search needs k = 3 for a question and k = 5 for a report.
- Saying "I am not sure" is a feature. The confidence check stops many wrong reports, at the cost of also flagging some correct answers.
- An evidence check only checks evidence. It confirms that facts fit the prediction, not that the prediction is right.
- Looking at the failures teaches more than the score. The photos revealed a wrong label and a food picture that the accuracy number hides.
- Locking the test set in code is safer than promising not to look at it.

## 11. AI usage and sources

**AI usage.** Claude (Anthropic), used through Claude Code, wrote most of the code, tests, documentation and this report, under my direction. The full statement is in the "AI Usage" section of the README. The application itself does not call Claude or any other paid model.

**Sources.** Dataset: [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10). Knowledge base: provided by the course. Pretrained model: torchvision ResNet18 with ImageNet weights (`IMAGENET1K_V1`), loaded from the `timm/resnet18.tv_in1k` mirror. Embedding model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Main libraries: PyTorch, ChromaDB, LangGraph, LangSmith, scikit-learn.
