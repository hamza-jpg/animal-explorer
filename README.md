# Animal Explorer

CSE 3123 Mathematical Methods in Artificial Intelligence homework. An agent that
classifies an animal image, retrieves facts about it from a ChromaDB knowledge
base, and writes a report. Built with PyTorch, ChromaDB, LangGraph and LangSmith.

> Status: Phase 2 (data) done: Animals-10 is split 70/15/15 and the split is
> saved in `results/split.csv`. Training is next.

[![CI](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml/badge.svg)](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml)

## Structure

```
src/
  config.py           # seed (42), paths and model settings shared by all scripts
  data.py             # Task 1: download Animals-10, stratified 70/15/15 split
  train.py            # Task 2: fine-tuning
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
python src/train.py
python src/evaluate.py
python src/build_vector_db.py
python src/main.py path/to/image.jpg
```

## Reproducibility

All seeds are 42. `config.set_seed()` seeds Python, NumPy and PyTorch (CPU and
CUDA) and turns on deterministic algorithms (cuDNN, cuBLAS); `config.seed_worker` and
`config.torch_generator()` make DataLoader workers and shuffling repeatable.
The same seed does not guarantee identical results on different hardware or
library versions. Package versions are pinned in `requirements.txt`.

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

Planned classifier settings (in `src/config.py`):

| Setting | Value |
| --- | --- |
| Model | ResNet18 (torchvision, ImageNet weights), new 10-class head |
| Image size | 224 x 224 |
| Optimizer | AdamW, lr 1e-3 (head) and 1e-4 (backbone), weight decay 1e-4 |
| Loss | Cross-entropy |
| Batch size | 32 |
| Epochs | 8 |
| Checkpoint selection | Best validation macro F1 (the test split is never used) |

CI runs on Python 3.12. Hardware, Python and PyTorch versions used for the real
training run will be recorded here after training.

## Acknowledgements

- Dataset: [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)
- Knowledge base: provided by the course (CSE 3123)
- Pretrained model and embedding model: to be listed

## AI Usage

_To be written: describe which AI tools were used, for which parts of the
project, and how their output was checked._
