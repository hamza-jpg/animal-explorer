# Retrieval quality: top-k = 3 vs top-k = 5

Collection: 60 passages from `knowledge_base/animal_explorer_knowledge_base.jsonl`,
embedded with `sentence-transformers/all-MiniLM-L6-v2`, cosine distance, stored in
`chroma_db/`. Numbers come from `python src/eval_retrieval.py` (raw results per
query in `retrieval_eval.json`). Embedding and search are deterministic, so a
re-run gives the same numbers.

| Metric | top-k = 3 | top-k = 5 |
| --- | --- | --- |
| Label query, filtered: topics covered (of 6) | 3.0 | 5.0 |
| Label query, unfiltered: right-animal passages | 1.000 | 1.000 |
| Questions: right card in top k (hit rate) | 1.000 | 1.000 |
| Questions: MRR | 0.867 | 0.867 |
| Questions: right-animal passages | 0.667 | 0.580 |

**What was tested.** (1) The query the agent will send for each of the 10 class
names (`retrieve.build_query`, which asks for identification, habitat, diet,
behaviour, life cycle and ecological role), with and without the animal
filter. (2) 20 hand-written questions, two per animal, that do not name the
animal (for example "Which mammal has a pregnancy of about 22 months?"), each
with the one card that answers it.

**Findings.**

- The embeddings separate the animals well. Even without the filter, every one
  of the top 5 cards for a class-name query is about that animal (precision 1.0
  at both k).
- For the hand-written questions the right card is always in the top 3, and
  first in 15 of 20 cases (MRR 0.867). In 4 of the other 5 it is second, behind
  another card about the same animal (for example the cat question about claws
  and whiskers ranks the "interesting facts" card, which also mentions whiskers,
  first). The hardest case is the horse question about hindgut fermentation: the
  cow and sheep digestion cards come first and the horse card is third, because
  all three talk about microbes digesting plant fibre. So k = 5 finds nothing that k = 3 missed here.
- The price of k = 5 on questions is noise: about 4 in 10 returned cards are
  about other animals (precision 0.58 vs 0.67), because there are only one or
  two good matches and the extra slots get filled with near neighbours.
- For a report, k = 3 covers only half of an animal's six topics. The cards it
  leaves out most often are behaviour (9 of 10 animals) and life cycle (9 of
  10). k = 5 covers 5 of 6 topics; life cycle is still the card most often left
  out (4 of 10 animals).

**Choice.** The agent uses k = 5 with the animal filter (`TOP_K=5` in
`src/config.py`). The filter keeps precision at 1.0, so the extra two cards add
facts rather than noise, and the report covers nearly every topic. For an
open question without a label, k = 3 is the better setting.

**Limits.** 60 cards and 20 questions is a small test; the questions were
written after reading the cards, so they share words with them and are easier
than real user questions. Distances are only comparable within one query.
