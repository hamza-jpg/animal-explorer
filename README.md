# Animal Explorer

CSE 3123 Mathematical Methods in Artificial Intelligence homework. An agent that
classifies an animal image, retrieves facts about it from a ChromaDB knowledge
base, and writes a report. Built with PyTorch, ChromaDB, LangGraph and LangSmith.

> Status: scaffold only. The tasks are not implemented yet.

## Structure

```
src/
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
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your LangSmith API key
```

## Run

```bash
python src/train.py
python src/evaluate.py
python src/build_vector_db.py
python src/main.py path/to/image.jpg
```

## Reproducibility

All seeds are 42. Document hardware, Python and PyTorch versions, and model
configuration here once training is done.

## Acknowledgements

- Dataset: [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10)
- Knowledge base: provided by the course (CSE 3123)
- Pretrained model and embedding model: to be listed

## AI Usage

_To be written: describe which AI tools were used, for which parts of the
project, and how their output was checked._
