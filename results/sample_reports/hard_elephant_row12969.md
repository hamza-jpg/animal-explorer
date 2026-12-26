# Animal Explorer report: Chicken

Image: `data/agent_eval_images/test_row12969.jpg`

## Animal identification

- Predicted animal: **Chicken**
- Classification confidence: 93.3% (threshold 84.0%)
- Top 3 guesses: Chicken 93.3%, Elephant 6.0%, Sheep 0.4%

## Retrieved animal information

### General description

Chicken. The chicken is a domesticated bird descended primarily from red junglefowl. It has feathers, a beak, two legs, and wings. Many chickens have a comb on the head and wattles below the beak, though size and shape vary. Adult males are commonly called roosters and adult females hens; young chickens are chicks. [1]

### Habitat

Chicken. Chickens are kept on farms, in backyards, and in other human-managed environments worldwide. They need suitable shelter, water, feeding space, and protection from predators and extreme weather. Some chickens range outdoors to forage; others live in enclosed production systems. Domestic chickens are not confined to a single natural habitat. [4]

### Diet

Chicken. Chickens are omnivores. They eat seeds, grains, green plant material, and small invertebrates such as insects and worms when available. Their beaks peck at food, and the muscular gizzard helps grind food after swallowing. A balanced managed diet supports growth, health, and egg production. [3]

### Behavior

Chicken. Chickens are social birds that may form dominance relationships commonly called a pecking order. They scratch the ground while foraging, dust-bathe to help maintain feathers, and roost when resting. Roosters may crow, and hens use a variety of calls. Domestic chickens can fly short distances, but most are not strong sustained fliers. [5]

### Interesting facts

Chicken. Chickens are an important source of eggs and meat in many food systems. In small-scale settings they may consume insects and contribute manure that can be composted appropriately. Different breeds have been selected for egg production, meat production, appearance, or dual-purpose use. Chicken care requires attention to welfare and hygiene. [2]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-03-01 | Identification | 0.305 | Encyclopaedia Britannica - Chicken; Smithsonian National Zoo - Domestic Chicken |
| [2] | KB-03-06 | Ecological role and interesting facts | 0.359 | Encyclopaedia Britannica - Chicken; Smithsonian National Zoo - Domestic Chicken |
| [3] | KB-03-03 | Diet and feeding | 0.382 | Encyclopaedia Britannica - Chicken; Smithsonian National Zoo - Domestic Chicken |
| [4] | KB-03-02 | Habitat and distribution | 0.394 | Encyclopaedia Britannica - Chicken; Smithsonian National Zoo - Domestic Chicken |
| [5] | KB-03-04 | Behavior and adaptations | 0.482 | Encyclopaedia Britannica - Chicken; Smithsonian National Zoo - Domestic Chicken |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (93.3% >= threshold 84.0%)
- Retrieval status: enough evidence: 5 fitting passage(s) about Chicken (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
