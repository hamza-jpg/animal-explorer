# Animal Explorer

CSE 3123 Mathematical Methods in Artificial Intelligence homework. An agent that
classifies an animal image, retrieves facts about it from a ChromaDB knowledge
base, and writes a report. Built with PyTorch, ChromaDB, LangGraph and LangSmith.

> Status: Phase 3 (classifier) done: ResNet18 is fine-tuned on the train split
> and the best checkpoint (epoch 6, validation macro F1 0.961) is chosen on the
> validation split. Evaluation on the test split is next.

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
python src/evaluate.py
python src/build_vector_db.py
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
the last one. These are validation numbers; the test-split scores come in
Phase 4 (`src/evaluate.py`).

The checkpoint is not in git (45 MB). Re-create it with `python src/train.py`
(or the Colab notebook); it is written to `models/best_model.pt`.

CI runs on Python 3.12.

## Acknowledgements

- Dataset: [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)
- Knowledge base: provided by the course (CSE 3123)
- Pretrained model: torchvision ResNet18 with ImageNet weights (`IMAGENET1K_V1`)
- Embedding model: to be listed

## AI Usage

_To be written: describe which AI tools were used, for which parts of the
project, and how their output was checked._
