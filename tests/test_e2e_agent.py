"""End-to-end run of the agent: a dummy model, the real KB in a real ChromaDB.

Everything is real except the classifier's weights: the checkpoint is a
ResNet18 whose last layer is set by hand, so its answer is known in advance
(a fixed animal at ~100%, or 10% for every animal). The photo goes through
``classify.predict_proba``, the 60 cards are embedded with all-MiniLM-L6-v2
and searched with ChromaDB, and LangSmith is off. Slow (downloads the
embedding model once), so CI runs it as its own job: ``pytest -m e2e``.
"""

import os

import pytest

pytestmark = pytest.mark.e2e

os.environ["LANGSMITH_TRACING"] = "false"  # never send traces from tests


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    import build_vector_db

    persist_dir = tmp_path_factory.mktemp("chroma_e2e")
    return build_vector_db.build(persist_dir=persist_dir, collection_name="e2e_kb")


def dummy_checkpoint(path, favourite=None):
    """ResNet18 with a hand-set head: always ``favourite`` (~100%), or a 10-way tie."""
    import torch

    import model as model_lib
    from config import CLASSES

    net = model_lib.build_model(pretrained=False)
    with torch.no_grad():
        net.fc.weight.zero_()
        net.fc.bias.zero_()
        if favourite:
            net.fc.bias[CLASSES.index(favourite)] = 20.0
    model_lib.save_checkpoint(net, path)
    return path


@pytest.fixture
def photo(tmp_path):
    from PIL import Image

    path = tmp_path / "photo.jpg"
    Image.new("RGB", (160, 120), color=(120, 110, 90)).save(path)
    return path


def make_app(checkpoint, collection):
    import agent
    import classify
    import retrieve

    return agent.build_graph(
        classify_fn=lambda p: classify.predict_proba(p, checkpoint_path=str(checkpoint)),
        search_fn=lambda q, k, label: retrieve.search(q, k, label, collection=collection),
    )


def test_confident_photo_gets_a_report_with_real_knowledge_base_facts(kb, photo, tmp_path):
    import agent

    ckpt = dummy_checkpoint(tmp_path / "elephant.pt", favourite="Elephant")
    state = agent.run_agent(photo, make_app(ckpt, kb))
    assert state["status"] == agent.SUCCESS
    assert state["predicted_class"] == "Elephant" and state["confidence"] > 0.99
    ids = [d["record_id"] for d in state["evidence_docs"]]
    assert len(ids) == 5 and all(i.startswith("KB-06-") for i in ids)
    assert all(i in state["report"] for i in ids)


def test_unsure_photo_gets_an_uncertain_report(kb, photo, tmp_path):
    import agent

    ckpt = dummy_checkpoint(tmp_path / "tie.pt")
    state = agent.run_agent(photo, make_app(ckpt, kb))
    assert state["status"] == agent.UNCERTAIN
    assert state["confidence"] == pytest.approx(0.1, abs=1e-4)
    assert "retrieve_information" not in state["steps"]


def test_animal_without_cards_gets_a_no_evidence_report(kb, photo, tmp_path):
    import agent
    import build_vector_db

    copy = build_vector_db.build(
        persist_dir=tmp_path / "chroma_no_sheep", collection_name="no_sheep"
    )
    copy.delete(where={"animal_label": "Sheep"})
    ckpt = dummy_checkpoint(tmp_path / "sheep.pt", favourite="Sheep")
    state = agent.run_agent(photo, make_app(ckpt, copy))
    assert state["status"] == agent.NO_EVIDENCE
    assert state["retrieval_attempts"] == agent.MAX_RETRIEVAL_ATTEMPTS
    assert state["steps"].count("retrieve_information") == 2


@pytest.mark.parametrize("animal", __import__("config").CLASSES)
def test_every_animal_gets_a_passage_for_every_report_section(kb, animal):
    """With the real 60 cards, the gap search fills what top-k 5 leaves out."""
    import agent
    import retrieve

    app = agent.build_graph(
        classify_fn=lambda p: {animal: 0.99},
        search_fn=lambda q, k, label: retrieve.search(q, k, label, collection=kb),
    )
    state = agent.run_agent("photo.jpg", app)
    assert state["status"] == agent.SUCCESS and state["retrieval_attempts"] == 1
    assert "No retrieved passage covers" not in state["report"]
    sections = {agent.section_for(d["topic"]) for d in state["evidence_docs"]}
    assert sections == {name for name, _, _ in agent.REPORT_SECTIONS}
    assert all(d["animal_label"] == animal for d in state["evidence_docs"])
