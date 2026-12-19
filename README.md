# Animal Explorer

CSE 3123 Mathematical Methods in Artificial Intelligence homework. An agent that
classifies an animal image, retrieves facts about it from a ChromaDB knowledge
base, and writes a report. Built with PyTorch, ChromaDB, LangGraph and LangSmith.

> Status: Phase 5 (knowledge base) done: the 60 knowledge-base passages are
> searchable in a saved ChromaDB collection, and top-k 3 and 5 are compared.
> The classifier scores 96.5% accuracy and 0.960 macro F1 on the locked test
> split. The LangGraph agent is next.

[![CI](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml/badge.svg)](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml)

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
  agent.py            # Task 4-5, 7: LangGraph workflow and report
  main.py             # entry point
knowledge_base/       # provided KB (JSONL is the ingestion source)
models/               # checkpoints (not committed)
results/              # curves, confusion matrix, graph, sample reports
docs/                 # diagrams from the assignment
notebooks/            # train_colab.ipynb: the same training on a free Colab GPU
tests/                # pytest unit tests (run in CI)
.github/workflows/    # CI: ruff lint, pytest, gitleaks secret scan
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your LangSmith API key
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .   # lint and formatting
pytest                                  # unit tests
```

CI (GitHub Actions) runs three jobs on every pull request and on `main`:

| Job | What it checks |
| --- | --- |
| Lint | `ruff check` and `ruff format --check` |
| Unit tests | `pytest` on CPU-only PyTorch, with LangSmith tracing turned off |
| Secret scan | `gitleaks` over the full git history, so no API key is ever committed |

CI never trains the model on a GPU; tests use tiny fixtures. Real training and
the 30-image evaluation are run locally.

## Run

```bash
python src/data.py        # downloads the dataset, writes results/split.csv (already committed)
python src/train.py       # ~80 min on a 4-core CPU, ~15-20 min on a Colab T4 GPU
python src/classify.py path/to/image.jpg   # prints e.g. "Cat (97.1% sure)"
python src/evaluate.py    # one-time test-split score, ~1 min on a CPU
python src/build_vector_db.py               # builds chroma_db/ once (~20 s)
python src/retrieve.py Elephant --top-k 5   # prints record IDs, topics, distances
python src/eval_retrieval.py                # top-k 3 vs 5 comparison
python src/main.py path/to/image.jpg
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
| Train | 16,487 (70%) | Fitting the model (the only split that will get augmentation) |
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
  error unless `allow_test=True` is passed, which only `src/evaluate.py` will do,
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
  image size, epoch and its validation macro F1 (not committed; about 45 MB);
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
fast enough for one image at a time. The agent will use the confidence to
flag uncertain predictions (`CONFIDENCE_THRESHOLD`, 0.6).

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

The checkpoint is not in git (45 MB). Re-create it with `python src/train.py`
(or the Colab notebook); it is written to `models/best_model.pt`.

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
  predicted animal, confidence), for the failure analysis in Phase 8;
- one `evaluate_test` line appended to `results/experiments.jsonl`.

**The test set is used once.** `evaluate.py` is the only file that unlocks the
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
has no cards for the label, the result is an empty list, which the agent will
treat as missing evidence. Any other text searches all 60 cards.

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
is always in the top 3 (first in 15 of 20), so k = 5 adds no hits there, only
cards about other animals. For a report, though, the filtered search returns k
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

## Acknowledgements

- Dataset: [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)
- Knowledge base: provided by the course (CSE 3123)
- Pretrained model: torchvision ResNet18 with ImageNet weights (`IMAGENET1K_V1`)
- Embedding model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Vector database: [ChromaDB](https://www.trychroma.com/)

## AI Usage

_To be written: describe which AI tools were used, for which parts of the
project, and how their output was checked._
