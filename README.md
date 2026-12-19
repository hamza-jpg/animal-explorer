# Animal Explorer

CSE 3123 Mathematical Methods in Artificial Intelligence homework. An agent that
classifies an animal image, retrieves facts about it from a ChromaDB knowledge
base, and writes a report. Built with PyTorch, ChromaDB, LangGraph and LangSmith.

> Status: Phase 1 (foundation) done: shared config, lint, tests and CI.
> The tasks themselves are not implemented yet.

[![CI](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml/badge.svg)](https://github.com/hamza-jpg/animal-explorer/actions/workflows/ci.yml)

## Structure

```
src/
  config.py           # seed (42), paths and model settings shared by all scripts
  train.py            # Task 1-2: seeded 70/15/15 split, fine-tuning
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
