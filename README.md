# Animal Explorer

CSE 3123 Mathematical Methods in Artificial Intelligence homework. An agent that
classifies an animal image, retrieves facts about it from a ChromaDB knowledge
base, and writes a report. Built with PyTorch, ChromaDB, LangGraph and LangSmith.

> Status: complete. The classifier scores 96.5% accuracy and 0.960 macro F1 on
> the locked test split. In the end-to-end test on 40 random test photos the
> agent named 38 animals correctly and flagged the other two as uncertain.

[![CI](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml/badge.svg)](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml)

The technical report is [`report.pdf`](report.pdf).

## Contents

- [Where to find each deliverable](#where-to-find-each-deliverable)
- [Structure](#structure)
- [Setup](#setup)
  - [Quick start: from nothing to a report](#quick-start-from-nothing-to-a-report)
- [Development](#development)
- [Run](#run)
- [Reproducibility](#reproducibility)
  - [Dataset split](#dataset-split)
- [Training (Task 2)](#training-task-2)
  - [Results](#results)
- [Evaluation (Task 2)](#evaluation-task-2)
  - [Test results](#test-results)
  - [Train vs validation vs test](#train-vs-validation-vs-test)
- [Knowledge base and retrieval (Task 3)](#knowledge-base-and-retrieval-task-3)
  - [Top-k 3 vs 5](#top-k-3-vs-5)
- [Agent (Tasks 4 and 5)](#agent-tasks-4-and-5)
  - [Confidence threshold](#confidence-threshold)
- [Reports (Task 7)](#reports-task-7)
- [LangSmith tracing (Task 6)](#langsmith-tracing-task-6)
  - [The three required traces](#the-three-required-traces)
- [End-to-end evaluation (Task 8)](#end-to-end-evaluation-task-8)
- [Acknowledgements](#acknowledgements)
- [AI Usage](#ai-usage)

## Where to find each deliverable

| Required deliverable | Where |
| --- | --- |
| Source code | `src/` |
| Installation and execution instructions | [Setup](#setup), [Run](#run) |
| Training configuration and split | [Training](#training-task-2), [Dataset split](#dataset-split), `src/config.py`, `results/split.csv` |
| Trained model | `models/best_model.pt`, [Quick start](#quick-start-from-nothing-to-a-report) |
| ChromaDB indexing and retrieval | `src/build_vector_db.py`, `src/retrieve.py`, `results/retrieval_report.md` |
| Compiled LangGraph application | `src/agent.py` (`build_graph`), run by `src/main.py` |
| Workflow diagram | `results/langgraph_workflow.png` and `.mmd` |
| LangSmith traces | [Three public traces](#the-three-required-traces), `results/langsmith_screenshots/`, `results/langsmith_traces.md` |
| Model evaluation | [Evaluation](#evaluation-task-2), `results/test_metrics.json`, `results/confusion_matrix.png`, `results/training_curves.png` |
| End-to-end evaluation | [End-to-end evaluation](#end-to-end-evaluation-task-8), `results/agent_eval.md`, `results/agent_eval_analysis.md` |
| At least five generated reports | `results/sample_reports/` |
| Technical report | `report.pdf` (source: `docs/report.md`) |

## Structure

```
src/
  config.py           # seed (42), paths and model settings shared by all scripts
  data.py             # Task 1: download Animals-10, stratified 70/15/15 split
  model.py            # ResNet18 + new 10-class head, image transforms, checkpoints
  train.py            # Task 2: fine-tuning, best checkpoint by val macro F1
  evaluate.py         # Task 2: test metrics and confusion matrix
  classify.py         # inference: image -> (class, confidence)
  build_vector_db.py  # Task 3: build persistent ChromaDB from the KB
  retrieve.py         # Task 3: top-k semantic search
  eval_retrieval.py   # Task 3: compares top-k 3 vs 5
  calibrate_threshold.py  # picks the confidence threshold on validation
  agent.py            # Tasks 4, 5, 7: LangGraph workflow, routes, report template
  main.py             # entry point: python src/main.py photo.jpg
  record_traces.py    # Task 6: records the 3 required LangSmith traces
  evaluate_agent.py   # Task 8: the whole agent on 40 held-out test photos
knowledge_base/       # provided KB (JSONL is the ingestion source)
models/               # best_model.pt, the trained model (other checkpoints are not committed)
results/              # curves, confusion matrix, graph, sample reports
docs/                 # assignment diagrams, report source (report.md) and its PDF builder
report.pdf            # the technical report
notebooks/            # train_colab.ipynb: the same training on a free Colab GPU
tests/                # pytest unit tests (run in CI)
.github/workflows/    # CI: ruff lint, unit tests, end-to-end agent, gitleaks secret scan
```

## Setup

You need Python 3.12 or 3.13 (the versions used here) and
several GB of free disk space for the packages, models and dataset.

**Linux / macOS**

```bash
git clone https://github.com/hamza-jpg/animal-explorer.git
cd animal-explorer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/hamza-jpg/animal-explorer.git
cd animal-explorer
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

On Windows, write `.venv\Scripts\python.exe` wherever this README says
`python`. That also works when PowerShell refuses to run the activate script.

`.env` is only for settings and the LangSmith key. Tracing is off in the copied
file, so everything runs without a key. To record traces, add your own key and
switch tracing on (see [LangSmith tracing](#langsmith-tracing-task-6)).

### Quick start: from nothing to a report

```bash
python src/build_vector_db.py          # makes chroma_db/ (~20 s)
python src/main.py path/to/photo.jpg   # prints the report
```

No training is needed: the trained model (`models/best_model.pt`, 43 MB) comes
with the repository. To train it yourself, run `python src/train.py` (about 80
minutes on a CPU, faster on a GPU) or use the free Colab notebook
`notebooks/train_colab.ipynb`. Training replaces the file; `git checkout
models/best_model.pt` brings the original back.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .   # lint and formatting
pytest -m "not e2e"                     # fast unit tests
pytest -m e2e                           # end-to-end agent (downloads all-MiniLM-L6-v2 once)
```

Tests never read `.env` and always run with LangSmith tracing off
(`tests/conftest.py`), so a local `.env` cannot change their results.

CI (GitHub Actions) runs four jobs on every pull request and on `main`:

| Job | What it checks |
| --- | --- |
| Lint | `ruff check` and `ruff format --check` |
| Unit tests | `pytest -m "not e2e"` on CPU-only PyTorch, with LangSmith tracing turned off |
| End-to-end agent | `pytest -m e2e`: the whole agent with a dummy model and a real ChromaDB of the 60 cards (real all-MiniLM-L6-v2), LangSmith off |
| Secret scan | `gitleaks` over the full git history, so no API key is ever committed |

CI never trains the model on a GPU; tests use tiny fixtures. Real training and
the 40-photo end-to-end evaluation are run locally.

## Run

```bash
python src/data.py        # downloads the dataset, writes results/split.csv (already committed)
python src/train.py       # ~80 min on a 4-core CPU, ~15-20 min on a Colab T4 GPU
python src/classify.py path/to/image.jpg   # prints e.g. "Cat (97.1% sure)"
python src/evaluate.py    # test-split score, ~1 min; refuses because the result is committed (new model: --force)
python src/build_vector_db.py               # builds chroma_db/ once (~20 s)
python src/retrieve.py Elephant --top-k 5   # prints record IDs, topics, distances
python src/eval_retrieval.py                # top-k 3 vs 5 comparison
python src/calibrate_threshold.py           # picks the confidence threshold on validation (~1 min)
python src/agent.py --export                # writes results/langgraph_workflow.mmd and .png
python src/main.py path/to/image.jpg        # runs the agent and prints the report
python src/record_traces.py --share         # the 3 LangSmith traces (needs a key in .env)
python src/evaluate_agent.py                # end-to-end evaluation on 40 test photos (~15 s)
```

## Reproducibility

All seeds are 42. `config.set_seed()` seeds Python, NumPy and PyTorch (CPU and
CUDA) and turns on deterministic algorithms (cuDNN, cuBLAS); `config.seed_worker` and
`config.torch_generator()` make DataLoader workers and shuffling repeatable.
The same seed does not guarantee identical results on different hardware or
library versions, and on a GPU a few PyTorch operations (such as the backward
pass of ResNet's average pooling) have no deterministic version, so GPU runs
can differ slightly from run to run. The number of DataLoader workers also
changes the augmentation random streams, so it is recorded in the experiment log. Package versions are pinned in `requirements.txt`.

### Dataset split

`src/data.py` downloads [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)
at a pinned commit (`config.DATASET_REVISION`) and splits its 23,554 images with
scikit-learn's `train_test_split`, stratified by class, `random_state=42`. As the
guidelines suggest, it first takes 70% for training, then cuts the other 30% in
half for validation and test.

| Split | Images | Used for |
| --- | --- | --- |
| Train | 16,487 (70%) | Fitting the model (the only split with augmentation) |
| Validation | 3,533 (15%) | Choosing hyperparameters and the best checkpoint |
| Test | 3,534 (15%) | Final evaluation only |

Per-class counts are in `results/split.json`. `results/split.csv` has one row per
image: its row number in the dataset, its label and its split. The file is
committed, so everyone trains and tests on the same images.

Guards, all checked by `pytest` in CI:

- the split is 70/15/15, every class keeps its share in every split, every
  image is in exactly one split and every label is a known class
  (`data.check_split`, run every time the file is loaded);
- re-running the split with seed 42 on the saved labels gives the saved file back;
- training code gets its images through `data.train_val_indices` (train and
  validation only). Asking `data.split_indices` for the test split raises an
  error unless `allow_test=True` is passed, which only `src/evaluate.py` does,
  and a test fails if `src/train.py` ever mentions the test split.

## Training (Task 2)

**In plain words.** ResNet18 is a network that already learned to recognise
1,000 everyday things from ImageNet photos. We keep what it learned (the
"backbone"), swap its last layer (the "head") for a new one with 10 outputs,
one per animal, and show it our training photos. After every batch it measures
how wrong it was (cross-entropy loss) and nudges its weights a little. The new
head learns fast (learning rate 1e-3); the backbone is only nudged gently
(1e-4) so it does not forget what it already knows. After each pass over the
training photos (an epoch) it takes a quiz on the validation photos. The epoch
with the best quiz score (macro F1) is saved as `models/best_model.pt`. The
test photos are never shown to it.

| Setting | Value (`src/config.py`) |
| --- | --- |
| Model | ResNet18 (torchvision, ImageNet `IMAGENET1K_V1` weights), new 10-class head |
| Image size | 224 x 224, ImageNet mean/std normalisation |
| Augmentation (train only) | random resized crop (70-100%), horizontal flip, light colour jitter |
| Validation preprocessing | resize to 256, centre crop 224 |
| Optimizer | AdamW, lr 1e-3 (head) and 1e-4 (backbone), weight decay 1e-4 |
| Loss | Cross-entropy |
| Batch size | 32 |
| Epochs | 8 |
| Checkpoint selection | Best validation macro F1 (the test split is never used) |

Each run writes:

- `models/best_model.pt`: weights of the best epoch, with the class names,
  image size, epoch and its validation macro F1 (43 MB; the final one is committed);
- `results/experiments.jsonl`: one JSON line per run with the settings, hardware
  and library versions, train/val loss, val accuracy and val macro F1 for every
  epoch, and the best epoch. Runs are appended, never overwritten;
- `results/training_history.csv` and `results/training_curves.png`: the same
  per-epoch numbers as a table and as loss / score curves.

### How to run it

- **Your own machine.** `python src/train.py`. It uses an NVIDIA GPU
  (`cuda`) or an Apple GPU (`mps`) when there is one, otherwise the CPU (about
  10 minutes per epoch on 4 cores). On Windows, run it from a terminal in the
  repo folder after `pip install -r requirements.txt`; if DataLoader workers give
  trouble, set `NUM_WORKERS=0` in `.env`.
- **Free GPU on Google Colab.** Open `notebooks/train_colab.ipynb` in Colab
  (File > Open notebook > GitHub, paste the repo URL), pick a T4 GPU and Run
  all. The last cell downloads one zip with the checkpoint and result files.
  Colab uses its own PyTorch version rather than the pinned one; the versions
  are recorded in the experiment log.
- **If a run stops halfway** (laptop sleeps, Colab disconnects):
  `python src/train.py --resume`. After every epoch the full training state
  (weights, optimizer, epoch, scores, random-number state) is saved to
  `models/last_best_model.pt`, and `--resume` carries on from there.
- **Quick check that everything works** (a minute on a CPU):
  `python src/train.py --limit 200 --epochs 1`. It writes `smoke_*` files
  (`models/smoke_best_model.pt`, `results/smoke_experiments.jsonl`, ...), so it
  never replaces the real model or results.

### Inference

```python
from classify import predict

predict("my_cat.jpg")  # -> ("Cat", 0.97): the class and its softmax probability
```

`classify.predict` loads `models/best_model.pt` once and reuses it. It applies
the same resize/crop/normalise steps as validation. `classify.predict_proba`
returns the probability of every class. Inference runs on the CPU, which is
fast enough for one image at a time. The agent uses the confidence to
flag uncertain predictions (`CONFIDENCE_THRESHOLD`, 0.84, picked on validation;
see [Agent](#agent-tasks-4-and-5)).

### Tests (CI, no real training)

`tests/test_train.py` uses random weights and a handful of tiny made-up images:
the model has 10 outputs; the train loader gives the same batches every time
with seed 42 and the validation loader is in order with no augmentation; AdamW gets the two learning rates and every weight
exactly once; augmentation is random but validation preprocessing is repeatable;
the data loaders read only train and validation rows (a fake dataset fails the
test if a test row is touched); the training loop lowers the loss, keeps the
epoch with the best validation macro F1 and saves it (re-scoring the saved
weights gives the same validation F1); `--resume` keeps the finished epochs and
carries on; smoke runs write separate files; scoring a pass changes no
weights; the experiment log appends runs; `predict` returns a known class and
a confidence between 0 and 1 that matches the top probability.

### Results

Full run on 19 December 2026: 8 epochs on a 4-core CPU (no GPU), 81.5 minutes,
Python 3.13, PyTorch 2.14.1, torchvision 0.29.2, 2 DataLoader workers. The
ImageNet weights were the torchvision `IMAGENET1K_V1` weights, loaded from the
Hugging Face mirror `timm/resnet18.tv_in1k` because `download.pytorch.org` was
blocked on that machine.

| Epoch | Train loss | Val loss | Val accuracy | Val macro F1 |
| --- | --- | --- | --- | --- |
| 1 | 0.226 | 0.137 | 95.4% | 0.949 |
| 2 | 0.099 | 0.120 | 96.0% | 0.957 |
| 3 | 0.074 | 0.122 | 96.3% | 0.958 |
| 4 | 0.064 | 0.142 | 96.2% | 0.955 |
| 5 | 0.052 | 0.128 | 96.1% | 0.954 |
| **6 (saved)** | **0.048** | **0.111** | **96.6%** | **0.961** |
| 7 | 0.036 | 0.165 | 96.0% | 0.954 |
| 8 | 0.043 | 0.180 | 95.7% | 0.952 |

![Training curves](results/training_curves.png)

**What the curves say.** The pretrained backbone already knows animals, so one
epoch reaches 95% on validation. After that the training loss keeps falling
but the validation loss stops improving and rises after epoch 6: the model
starts memorising training photos instead of learning more about animals
(overfitting). That is why the checkpoint is the best validation epoch (6), not
the last one. These are validation numbers; the test-split scores are in
[Evaluation](#evaluation-task-2) below.

The checkpoint from this run is in the repository as `models/best_model.pt`.

CI runs on Python 3.12.

## Evaluation (Task 2)

**In plain words.** The test photos are the final exam. The model never saw
them while learning (train) or while we picked its best day (validation). Now
it looks at each of the 3,534 test photos once and guesses the animal.

- **Accuracy**: right guesses out of all photos.
- **Precision** for one animal, say Cat: of the photos it *called* Cat, how
  many really were cats. ("When it says cat, can I believe it?")
- **Recall** for Cat: of the photos that really *are* cats, how many it found.
  ("Does it miss cats?")
- **F1**: one number that is high only when precision and recall are both high.
- **Macro**: the plain average over the 10 animals, so Elephant (155 test
  photos) counts as much as Dog (722).
- **Confusion matrix**: a 10 x 10 table. Each row is the true animal, each
  column the guess. The diagonal is right answers; anything off it shows which
  animals get mixed up.

`python src/evaluate.py` loads `models/best_model.pt`, scores the test rows of
`results/split.csv` in a fixed order with the validation preprocessing (no
augmentation) and writes:

- `results/test_metrics.json`: accuracy, macro and per-class precision /
  recall / F1, test loss, the confusion matrix, the most common mix-ups and the
  train / validation / test comparison below;
- `results/test_per_class.csv`: the per-class table;
- `results/confusion_matrix.png`: counts, and each row as a share of that animal;
- `results/test_mistakes.csv`: every wrong guess (dataset row, true and
  predicted animal, confidence), for the failure analysis in
  [End-to-end evaluation](#end-to-end-evaluation-task-8);
- one `evaluate_test` line appended to `results/experiments.jsonl`.

**The full test set is scored once.** (Later, [Task 8](#end-to-end-evaluation-task-8)
runs the finished agent on 40 random test photos and 20 known mistakes, with
nothing tuned on the results.) `evaluate.py` is the only file that unlocks the
test split (`data.split_indices(..., allow_test=True)`; a test fails if any
other file in `src/` does). If `results/test_metrics.json` already exists it
refuses to run again unless `--force` is given, so the test set cannot quietly
become a second validation set. `--force` is meant only for scoring a newly
trained model. `--limit N` does a quick smoke run on N test images and writes
`smoke_*` files instead; N may be at most a tenth of the test split, so a
smoke run cannot be a hidden second full evaluation. `results/test_metrics.json`
is written last, so a run that crashes halfway does not lock the test set. The
train / validation numbers are read from the training log for the
checkpoint's own epoch only; if that epoch is not in the log the comparison is
left out rather than mixing in another run.

### Test results

Run on 19 December 2026 on a 4-core CPU (42 seconds), checkpoint from epoch 6.

| Metric | Test |
| --- | --- |
| Accuracy | **96.5%** (3,412 of 3,534 right, 122 wrong) |
| Macro precision | 0.966 |
| Macro recall | 0.954 |
| Macro F1 | **0.960** |
| Cross-entropy loss | 0.117 |

| Animal | Precision | Recall | F1 | Test photos |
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
| **Macro average** | **0.966** | **0.954** | **0.960** | 3,534 |

![Confusion matrix](results/confusion_matrix.png)

**Where it goes wrong.** The biggest mix-ups are butterflies called spiders
(12), sheep called cows (10), cows called horses (7), cats called dogs (6) and
dogs called cows (6). These are animals that share a shape or a setting: thin legs and
patterned wings on a flower, or four-legged farm animals on grass. Dog is the
most common class, so the model leans towards "Dog" when unsure. Cow has the
lowest precision (0.918): many things it calls a cow are really sheep or dogs.
Sheep and Elephant have the lowest recall (about 0.91): it misses about 1 in 11
of them. Spider and Squirrel are the easiest. On average the model is 97.5%
confident, and some wrong answers are made with near-100% confidence, so a high
confidence alone does not prove a guess is right.

### Train vs validation vs test

Same checkpoint (epoch 6), numbers from `results/training_history.csv` and
`results/test_metrics.json`:

| | Train | Validation | Test |
| --- | --- | --- | --- |
| Accuracy | 98.4% | 96.6% | 96.5% |
| Macro F1 | not logged | 0.961 | 0.960 |
| Loss | 0.048 | 0.111 | 0.117 |

**Why they differ, simply.** The **training** score is the best because those
are the photos the model studied, like a quiz from the homework you practised.
(It is measured during the epoch with augmented photos and while the weights
are still changing, so it is only a rough number.) **Validation** is a fair
quiz on photos it never studied, but we *did* use it to pick epoch 6 out of 8,
so it is very slightly flattering: we kept the best of 8 tries. **Test** is
the real exam: photos it never studied *and* that played no part in any
choice, so it is the honest estimate of how the model does on new photos. Test
and validation are almost the same (accuracy 96.55% vs 96.60%, macro F1 0.960
vs 0.961), which says the model was
not tuned to the validation photos and that the 1.9-point gap from training is
ordinary, mild overfitting, not a problem.

### Tests (CI, no real data)

`tests/test_evaluate.py` checks the metrics against a small example worked out
by hand (accuracy, per-class and macro precision / recall / F1, confusion
matrix), that an animal the model never predicts gets 0 instead of an error,
the order of the top mix-ups, that the comparison reads the checkpoint's own epoch and
refuses a log from another run, that the plot is a real PNG, that smoke runs write separate
files and that only `evaluate.py` unlocks the test split. With a random-weight
model and a fake dataset that fails if any non-test row is read, it checks
that the test loader reads every test row once and in order with no
augmentation, that `evaluate()` writes every file and log line, that a second
run is refused without `--force`, that a crash halfway does not lock the test
set, that a smoke `--limit` cannot cover the whole test split, and that batch evaluation agrees with
`classify.predict` for one image.

## Knowledge base and retrieval (Task 3)

**In plain words.** The knowledge base is 60 short fact cards, six for each
animal (identification, habitat, diet, behaviour, life cycle, ecological
role). A small sentence model, all-MiniLM-L6-v2, turns each card into a list
of 384 numbers so that cards with similar meaning get similar numbers.
ChromaDB keeps the cards, their numbers and their labels in the `chroma_db/`
folder. To answer a question, the question gets its own 384 numbers and
ChromaDB returns the k cards that are closest. Closeness is the cosine
distance: 0 means the same meaning, bigger means less alike.

| Setting | Value |
| --- | --- |
| Ingestion source | `knowledge_base/animal_explorer_knowledge_base.jsonl` only (the TXT and PDF hold the same cards and are not indexed, so nothing is stored twice) |
| Passages | 60, one per JSONL record, ID = `record_id` (e.g. `KB-06-01`) |
| Metadata | `record_id`, `animal_label`, `topic`, `sources` (joined with ` \| `), `source_document`, `classification`, `scope_note` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, local CPU, no API |
| Distance | cosine (`hnsw:space`), similarity = 1 - distance |
| Storage | `chromadb.PersistentClient` in `chroma_db/` (not committed; rebuild with `src/build_vector_db.py`) |

`build_vector_db.py` checks every record (all fields present, label is one of
the classifier's 10 class names, no repeated IDs) and rebuilds the collection
from scratch, so running it twice still gives 60 cards. `retrieve.get_collection()`
opens the saved collection without rebuilding.

```python
from retrieve import retrieve

retrieve("Elephant", top_k=5)  # a predicted label
retrieve("Which animal spins silk webs?", top_k=3)  # or any question
# -> [{"record_id": "KB-06-02", "animal_label": "Elephant", "topic": "Habitat and distribution",
#      "text": "...", "sources": [...], "distance": 0.279, "similarity": 0.721}, ...]
```

A class name (any letter case) becomes a question that asks for the report topics
(`retrieve.build_query`), and only that animal's cards are searched (a
metadata filter), so a cat photo can never get dog facts. If the collection
has no cards for the label, the result is an empty list, which the agent
treats as missing evidence. Any other text searches all 60 cards.

### Top-k 3 vs 5

`src/eval_retrieval.py` runs the 10 class-name queries and 20 hand-written
questions (two per animal, without naming the animal, each with the one card
that answers it). Full write-up: [`results/retrieval_report.md`](results/retrieval_report.md);
raw results: `results/retrieval_eval.json`.

| Metric | top-k = 3 | top-k = 5 |
| --- | --- | --- |
| Class-name query, filtered: topics covered (of 6, = k by design) | 3.0 | 5.0 |
| Class-name query, unfiltered: right-animal passages | 1.000 | 1.000 |
| Questions: right card in top k (hit rate) | 1.000 | 1.000 |
| Questions: MRR | 0.867 | 0.867 |
| Questions: right-animal passages | 0.667 | 0.580 |

Without the filter, all top-5 cards for a class name are about that animal,
but that mostly shows the name is matched (the query and every card start with
the animal's name). For the questions, which do not name the animal, the right card
is always in the top 3 (first in 15 of 20), so k = 5 adds no hits there, and
22 of its 40 extra cards are about other animals. For a report, though, the filtered search returns k
of an animal's six topic cards (one card per topic, so this is by design), and
at k = 3 it most often leaves out behaviour and life cycle; k = 5 covers five of six. The agent therefore uses **k = 5 with the animal filter**
(`TOP_K` in `src/config.py`): the filter keeps every card on-topic, and the two
extra cards add facts instead of noise. The question set is small and was
written after reading the cards, so it is easier than real questions.

### Tests (CI, no model download)

`tests/test_retrieval.py` builds a real ChromaDB in a temporary folder, with a
tiny stand-in embedding (hashed word counts) instead of all-MiniLM-L6-v2, so
CI downloads no model. It checks that only the JSONL file is read, that the
real file has 60 cards (six per class, unique IDs), that bad records (unknown
label, empty text or sources, repeated ID) are rejected, that the collection
reopens from disk with 60 cards and their metadata, that rebuilding does not
duplicate cards, that a missing collection gives a helpful error, that a label
search returns k cards of that animal, closest first, with IDs, sources and
distances, that a free-text question finds the right card, that a label with no
cards returns nothing (and a k above six returns the six cards), that class
names match in any letter case, that `get_collection` reopens the saved
collection, refuses one built with another embedding model and is refreshed
after a rebuild, and that the hit rate and MRR match a hand-worked example.

## Agent (Tasks 4 and 5)

**In plain words.** The agent is a small flowchart. A note (the *state*) goes
from box to box. Each box (a *node*) does one job and writes its answer on the
note. At two places the note says which way to go next (a *conditional
route*), like a "choose your own adventure" book.

![LangGraph workflow](results/langgraph_workflow.png)

| Node | Job |
| --- | --- |
| `classify_image` | Runs the classifier: predicted animal, confidence, top 3 guesses. A photo that cannot be read is caught and noted as an error. |
| `check_prediction` | Confident if confidence >= `CONFIDENCE_THRESHOLD` (0.84), otherwise uncertain. |
| `retrieve_information` | Searches ChromaDB for the predicted animal only, top-k 5, then fills any empty report section with that animal's card for it (see [Reports](#reports-task-7)). On the second try (the fallback) it asks one short question per report topic over all cards (top 3 each, no label filter). |
| `check_evidence` | Keeps passages that are about the predicted animal and close enough (cosine distance <= 0.6), adding them to those kept from the first try. Enough evidence = at least 2 such passages. |
| `generate_report` | Writes a Markdown report from a template: success, uncertain, no evidence or error. |
| `finish` | Stamps the final status and returns the state. |

**The two routes.**

1. *Confidence check* (after `check_prediction`). Confident: go and look up
   facts. Uncertain (or the photo could not be read): skip the search and write
   an "uncertain" (or "error") report with the top 3 guesses and no facts,
   because facts about a wrong guess would be confidently wrong.
2. *Evidence check* (after `check_evidence`). Enough: write the report with the
   facts and their record IDs. Not enough on the first try: search once more
   in a different way (the controlled fallback). Still not enough: write a
   "not enough evidence" report with no facts instead of guessing.

What the fallback can and cannot do: it asks smaller questions and drops the
label filter, so it can find cards that one long question ranked too far away
or whose label metadata does not match exactly. `check_evidence` still keeps
only cards about the predicted animal, so another animal's facts never reach
the report. It cannot create facts: if the knowledge base has no cards for the
animal (or ChromaDB is missing), the fallback also finds nothing and the run
ends with the no-evidence report. With the provided 60 cards every animal
passes on the first try (distances 0.24 to 0.48); the 0.6 limit sits between
those and a cat question against dog cards (0.57 and up) or an off-topic
question (0.89 and up), measured with the Phase 5 class-name queries, not with
any test image.

**It cannot loop forever.** The only loop is "search again", and it is allowed
`MAX_RETRIEVAL_ATTEMPTS = 2` times in total. LangGraph is also run with
`recursion_limit = 12`; the longest real path is 8 steps (start to finish
through the retry), and a test checks that the cap really stops a run.

**Shared state** (`agent.AgentState`): `image_path`, `predicted_class`,
`confidence`, `top_candidates`, `prediction_check`, `retrieved_docs`,
`retrieval_attempts`, `evidence_docs` (the fitting passages the report uses),
`evidence_ok`, `evidence_reason`, `report`, `status`
(`success` / `uncertain` / `no_evidence` / `error`), `errors` and `steps` (the
path taken, node by node). `errors` and `steps` are added to by every node
instead of overwritten.

```bash
python src/main.py photo.jpg                   # prints the report and the path taken
python src/main.py photo.jpg --json            # the whole final state
python src/main.py photo.jpg --save results/sample_reports/photo.md
```

The graph is built with `StateGraph(AgentState)` and compiled with
`graph.compile()` in `agent.build_graph()`. No checkpointer is used, so the
run state is not saved between runs (it is returned by `run_agent`). The
report is described in [Reports](#reports-task-7) and the traces in
[LangSmith tracing](#langsmith-tracing-task-6).

**The picture.** `python src/agent.py --export` writes
`results/langgraph_workflow.mmd` (Mermaid text, from
`app.get_graph().draw_mermaid()`) and draws the PNG with LangGraph's
`draw_mermaid_png`, which uses the mermaid.ink web service. LangGraph draws
one arrow per pair of boxes, so arrows that share a target list every decision
on them (e.g. "uncertain / error"). The committed PNG was drawn from the same
`.mmd` with the Mermaid JavaScript library in a local browser, because
mermaid.ink was blocked on the build machine. A test checks that the committed
`.mmd` matches the graph; the PNG is only checked to be a PNG, so re-run
`--export` after changing the graph.

### Confidence threshold

**In plain words.** Below the line, the agent says "I'm not sure". A line too
low lets wrong guesses through as if they were right; a line too high says
"not sure" about photos it got right. `src/calibrate_threshold.py` runs the
model once over the 3,533 validation photos (never the test photos), saves
every guess in `results/val_predictions.csv` and, for every line from 0.30 to
0.99, counts the mistakes it would catch and the right answers it would flag.
Rule: the highest Youden's J (share of mistakes caught minus share of right
answers flagged) among lines that flag at most 5% of photos, so the agent stays
useful. Why 5%: the classifier is right about 97% of the time, so flagging
much more than its error rate (3.4% on validation) would mostly flag right
answers; 5% leaves room to catch most mistakes while about 19 of 20 photos
still get a full report. Results: `results/threshold_val.json`,
`results/threshold_val.png`, and a `calibrate_threshold` line in
`results/experiments.jsonl`.

| Threshold | Photos flagged | Mistakes caught (of 120) | Right answers flagged | Accuracy when confident |
| --- | --- | --- | --- | --- |
| 0.50 | 0.6% | 11 | 10 | 96.9% |
| 0.60 | 1.8% | 36 | 27 | 97.6% |
| 0.70 | 3.0% | 51 | 54 | 98.0% |
| **0.84 (chosen)** | **4.9%** | **74** | **98** | **98.6%** |
| 0.90 | 5.8% | 83 | 122 | 98.9% |
| 0.95 | 7.9% | 92 | 186 | 99.1% |

![Threshold on validation](results/threshold_val.png)

J keeps rising almost all the way to 0.99, so the 5% cap does most of the
deciding: from 0.86 up, more than 5% of photos are flagged, and of the lines
below that, 0.84 has the best J (0.85 flags two more right answers and catches
no extra mistake). It catches 62% of the
validation mistakes and keeps 98.6% of confident answers right. It cannot
catch them all: as Phase 4 found on the test set, some mistakes are made with
near-100% confidence (11 of the 120 validation mistakes were at 99% or more),
so every report says that a confident answer can still be wrong.

### Tests

`tests/test_agent.py` (unit, fast) uses a stand-in classifier and search, so
every route can be forced: the full success path and the exact node order, the
uncertain path that never calls the search, the missing-evidence path that
retries once with one query per topic and then gives up, a fallback that
rescues the report, passages from both tries adding up, the fallback never
letting another animal's card into the report, an unreadable photo, a crashing search, the threshold
boundary (0.8399 is uncertain, 0.84 is confident), passages about another
animal or too far away not counting as evidence, both route functions on
their own, the step cap, the exported Mermaid file and `main.py` (printing,
`--save`, `--json`, exit code). It also checks the threshold maths on a
hand-worked example, that `config.CONFIDENCE_THRESHOLD` is the one saved from
validation, and, by running the threshold script on a fake split that records
every row it reads, that it reads only validation rows.

`tests/test_e2e_agent.py` (CI job "End-to-end agent") runs the real pipeline
with a dummy ResNet18 checkpoint whose last layer is set by hand, so its
answer is known: always Elephant at ~100% gives a success report with five
real Elephant cards; a 10-way tie (10%) gives an uncertain report; always
Sheep, on a copy of the knowledge base with the Sheep cards removed, gives a
no-evidence report after two searches.

## Reports (Task 7)

**In plain words.** The report is a form with fixed boxes. Python fills the
boxes from the agent's note; no language model writes anything. Every fact
sentence is copied word for word from a knowledge-base card and ends with a
number like `[2]`. Row `[2]` of the Evidence table says which card that was
(its record ID), how close it was to the question and where the card's facts
come from. So every claim can be checked.

| Part | What it holds |
| --- | --- |
| Animal identification | Predicted animal, classification confidence (and the threshold), top 3 guesses |
| Retrieved animal information | General description, Habitat, Diet, Behavior, Interesting facts |
| Evidence | One row per card used: reference number, record ID, topic, cosine distance, sources |
| System information | Classification status, retrieval status, report status, the path through the graph, warnings |

Which cards go where: Identification -> General description; Habitat and
distribution -> Habitat; Diet and feeding -> Diet; Behavior (and adaptations
or communication) -> Behavior; Life cycle and Ecological role -> Interesting
facts (`agent.REPORT_SECTIONS`).

**Filling empty sections.** The main search keeps the 5 closest of an
animal's 6 cards, so one report section was often left empty (Phase 5 found
behaviour and life cycle are cut most often). After the main search,
`agent.fill_report_gaps` looks at each empty section and picks the closest of
that animal's cards whose topic belongs to it (from the card's metadata). A
short question like "Spider: behavior" is not enough by itself: it ranks the
spider behaviour card only fourth of six, because every spider card is about
spiders. The top-up runs only when the main search already found the animal's
cards, still uses the animal filter and the same 0.6 distance limit, so it
cannot bring in another animal's facts or hide missing evidence. With the
provided knowledge base all 10 animals get all five sections (an end-to-end
test checks this).

When there are no facts the report says why instead of leaving gaps:

| Status | Retrieved animal information | Main warning |
| --- | --- | --- |
| `success` | The five sections with references | A confident answer can still be wrong |
| `uncertain` | Not retrieved: facts about a wrong guess would be confidently wrong | Low confidence, with the other top guesses |
| `no_evidence` | Not enough evidence: no facts rather than guessing | The knowledge base gave too little |
| `error` | Nothing (no prediction) | The error message |

Sample reports from the real model and ChromaDB are in
`results/sample_reports/` (`trace_success.md`, `trace_uncertain.md`,
`trace_missing_evidence.md`, and 30 more from the
[end-to-end evaluation](#end-to-end-evaluation-task-8)).

## LangSmith tracing (Task 6)

**In plain words.** LangSmith is a website that works like a flight
recorder for the agent. Every run is saved as a *trace*: a tree that shows
each box of the flowchart in the order it ran, what went in and what came
out, and which way each crossroad went. If a report looks wrong, the trace
shows at which step it went wrong.

**What a trace shows.** LangGraph traces itself once tracing is on. One run
is called `animal-explorer-agent` and contains:

| Required by the assignment | Where in the trace |
| --- | --- |
| Workflow execution, node order | The child runs `classify_image`, `check_prediction`, ... `finish`, in order |
| Classification results | `classifier` (a tool run inside `classify_image`): the probability of every class |
| Retrieval inputs and results | `knowledge_base_search` (a retriever run): the question, top-k and animal filter, and the cards found with record ID, topic and distance |
| Conditional routing decisions | `route_after_prediction` (confident / uncertain / error) and `route_after_evidence` (enough / retry / give_up) |
| Errors or fallback operations | The second `retrieve_information` with one search per topic. Errors are caught inside the nodes (so the run still ends with a report), so they show in the `errors` field of the node's output, not as a red failed run |
| Final output | The root run's output: status, report and the whole state |

Each run also gets tags and metadata (case name, true animal, dataset row,
which knowledge base), so it can be found and filtered in LangSmith.

**Keeping the key secret.** The repository is public, so the LangSmith key
lives only in a local `.env` file, which `.gitignore` excludes. `config.py`
reads it; nothing prints it or writes it to a file. CI runs with tracing off
and has no key. A test fails if `.env` is ever tracked or if anything shaped
like a real LangSmith key appears in a tracked file, and gitleaks
scans the whole history.

### The three required traces

**Recorded traces (public, read-only links):**
[success](https://aws.smith.langchain.com/public/768b9a1c-ead2-4c52-9581-b1e8e37711e8/r),
[uncertain](https://aws.smith.langchain.com/public/051967cc-ae4a-445a-b481-2397ac0d76f9/r),
[missing evidence](https://aws.smith.langchain.com/public/e2608b37-af92-479a-bfdf-ba0f2cc9cb27/r).
Recorded on 26 December 2026; details in `results/langsmith_traces.md`.
LangSmith may delete traces after some time, so screenshots are kept here too.

Success: every step ran once.

![LangSmith trace of the success case](results/langsmith_screenshots/trace_success.png)

Uncertain: straight from the confidence check to the report, no search.

![LangSmith trace of the uncertain case](results/langsmith_screenshots/trace_uncertain.png)

Missing evidence: the search ran twice, then the agent gave up.

![LangSmith trace of the missing-evidence case](results/langsmith_screenshots/trace_missing_evidence.png)

`src/record_traces.py` runs the real agent (real model, real ChromaDB) on
three validation photos (never test photos), picked from
`results/val_predictions.csv`:

| Case | Photo | What happens |
| --- | --- | --- |
| `success` | Row 1631, a clear cat | Cat at 100% -> 5 cards -> full report |
| `uncertain` | Row 17376, a distant flock of sheep | Cow at 43.8% (wrong, and below 0.84) -> no search, uncertain report |
| `missing_evidence` | Row 16404, a clear sheep | Sheep at 100%, searched in a temporary copy of the knowledge base without the six Sheep cards -> nothing found, one fallback search, no-evidence report |

The third case removes cards on purpose: with the full knowledge base every
animal has cards, so missing evidence cannot happen on its own. The copy is
temporary; the real `chroma_db/` is not changed.

The photos are copied out of the dataset into `data/trace_images/`
(git-ignored). The script writes the three reports to
`results/sample_reports/trace_*.md` and the links to
`results/langsmith_traces.md` and `.json`.

**How to record them (once, on your own computer).**

1. Make a free account at [smith.langchain.com](https://smith.langchain.com),
   open **Settings > API Keys** and create a **Personal Access Token**
   (it starts with `lsv2_pt_`). Copy it.
2. In the repository folder, copy `.env.example` to `.env` (Windows:
   `copy .env.example .env`), open `.env` in a text editor, set `LANGSMITH_TRACING=true` and replace
   `your-langsmith-api-key` with your key (no spaces or quotes). Save. Never
   commit `.env`. LangSmith has several regions: if your LangSmith address
   is not plain `smith.langchain.com` (for example `eu.`, `apac.`, `aws.` or
   `azure.smith.langchain.com`), set `LANGSMITH_ENDPOINT` to the same address
   with `api.` added, e.g. `https://aws.api.smith.langchain.com`.
3. Build the knowledge base once if `chroma_db/` is missing:
   `python src/build_vector_db.py`.
4. Test the key: `python src/record_traces.py --check`. It sends no trace;
   on a 401/403 it lists the usual fixes (region endpoint, key type, workspace ID).
5. Run `python src/record_traces.py --share`. It prints one line per case
   and a link for each trace. `--share` makes public read-only links, so a
   reader without a LangSmith account can open them; leave it out to keep
   the traces private.

On Windows, if PowerShell refuses to run `.venv\Scripts\activate`
("running scripts is disabled"), skip it and call the environment's Python
directly, e.g. `.venv\Scripts\python.exe src/record_traces.py --share`.

`python src/record_traces.py --dry-run` runs the same three cases with
tracing off and needs no key (that is how the reports were checked).

### Tests (CI, no key, no network)

`tests/test_reports.py` checks the report template: every required part is
there; every fact sentence is copied word for word from a retrieved card and
its `[n]` points to that card's row in the Evidence table; cards land in the
right sections; empty sections and reports without facts say why; the gap
top-up fills a missed section with a card of the same animal, runs only when
needed and never adds another animal's card. Tracing is checked with a fake
LangSmith client that keeps the runs instead of sending them: the trace has
every node, the classifier and search runs and both route decisions in order,
the search's question and cards, the given run ID, tags and metadata, and the
retry and give-up decisions on the missing-evidence path.

`tests/test_record_traces.py` checks that the three trace photos are
validation rows (from `results/split.csv`), that the uncertain one really was
below the threshold on validation, that the script stops before doing
anything without a key (or with the placeholder key), that its settings never
contain the key, the summary file, and the `.env` and key checks above.

## End-to-end evaluation (Task 8)

**In plain words.** Phase 4 tested only the part that names the animal. This
tests the whole machine: photo in, report out, on photos the model never
learned from. For every photo a script checks: was the animal right, were the
fact cards about that animal, is the report complete, did the flowchart take
the right turns, and how long did it take?

`python src/evaluate_agent.py` writes `results/agent_eval.md` (all tables),
`results/agent_eval.csv` (one row per run) and `results/agent_eval.json`. The
discussion of successes and failures is in
[`results/agent_eval_analysis.md`](results/agent_eval_analysis.md).

| Group | Photos | Why |
| --- | --- | --- |
| `sample` | 40 test photos, 4 per animal, drawn at random with seed 42 | The fair score |
| `hard` | 20 known classifier mistakes from `results/test_mistakes.csv` (per animal, the one it was most sure of and the one it was least sure of) | Shows what happens when the classifier is wrong; chosen because they are wrong, so not a score |
| `no_cards`, `one_card` | 10 confident `sample` photos each, one per animal, with none or only one of that animal's six cards left in a temporary knowledge base | Missing evidence, which cannot happen with the full knowledge base |

| Check | `sample` | `hard` | `no_cards` | `one_card` |
| --- | --- | --- | --- | --- |
| Animal right | **38 of 40 (95%)** | 0 of 20 | 10 of 10 | 10 of 10 |
| Full report, right animal | 38 | 0 | 0 | 0 |
| Full report, wrong animal | **0** | 8 | 0 | 0 |
| "Uncertain" report | 2 (both wrong guesses) | 12 | 0 | 0 |
| "No evidence" report | 0 | 0 | 10 | 10 |
| Cards about the animal in the photo | 210 of 210 | 0 of 42 | none found | 10 of 10 |
| Correct path through the graph | 40 of 40 | 20 of 20 | 10 of 10 | 10 of 10 |
| Complete report | 40 of 40 | 20 of 20 | 10 of 10 | 10 of 10 |

The card row needs care. The search depends only on the predicted animal, so
the 38 full reports repeat 10 different searches, and the agent's own filter
guarantees that the cards match the *prediction*. The row therefore mostly
says that the predictions were right. Search quality itself is measured in
[`results/retrieval_report.md`](results/retrieval_report.md).

Time: about 0.04 s per photo on a 4-core CPU (the slowest `sample` photo took
under 0.1 s), 0.09 to 0.14 s when the fallback search runs, and about 2.6 s for
the first photo because the models are loaded then. LangSmith was off.

**What it means.** The flowchart always did what it should; the weak spot is a
classifier that is wrong *and* sure. Then the search faithfully finds cards
about the wrong animal and the report looks perfect. On the full test set 35
of the 122 mistakes are at or above the 0.84 line, so about 1 photo in 100
would get such a report. 40 photos is a small sample: 95% here fits the 96.5%
on the full test split.

**Test-set rules.** The sample is drawn by `evaluate.sample_test_rows` (still
the only file that unlocks the test split), before any photo is looked at, and
may use at most a tenth of the split. The 20 `hard` photos were chosen from the
saved test mistakes, only to study failures. Nothing was tuned on these results: the
model, threshold and search settings were fixed in earlier phases.

`tests/test_evaluate_agent.py` checks the checker: that it notices a wrong
path, an empty section, a changed or added fact, swapped sections, a wrong reference and facts in an
uncertain report, that the sample is seeded, balanced and test-only, and that
removed cards are put back.

## Acknowledgements

- Dataset: [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)
- Knowledge base: provided by the course (CSE 3123)
- Pretrained model: torchvision ResNet18 with ImageNet weights (`IMAGENET1K_V1`)
- Embedding model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Vector database: [ChromaDB](https://www.trychroma.com/)

## AI Usage

I used Claude (Anthropic) through Claude Code for this homework, and I used it
heavily. All commits are under my name, including those with code that Claude
wrote.

**What Claude did**

- Wrote most of the Python code, the tests, the CI setup and the Colab notebook.
- Ran the model training, the evaluations and the retrieval comparison on a
  cloud computer.
- Wrote the 20 retrieval test questions and suggested design choices, such as
  ResNet18, top-k 5 and the way the confidence threshold is chosen.
- Drafted the documentation: this README, the result write-ups and `report.pdf`.
- Reviewed each phase's pull request in a separate session that had not
  written the code. Problems found in those reviews were fixed before merging.

**What I did**

- Set the working rules: automated tests in CI, an end-to-end test, a separate
  review for every phase, and a README kept up to date.
- Chose between the suggested options, decided when each phase started and was
  merged, and asked for explanations along the way.
- Set up my LangSmith account and ran the trace recording on my own computer.

**How the output was checked**

- Unit tests and an end-to-end test run on every pull request.
- The numbers in this README and in the report come from result files written by
  the scripts in `src/`, which are kept in `results/`.
- The test split is locked in code, so it cannot be used by accident for training
  or for choosing the model.

**What AI is not used for.** The application does not call Claude or any
other paid API. The classifier, the embeddings and the search are open-source
models that run locally, and the reports are filled in by a Python template.
