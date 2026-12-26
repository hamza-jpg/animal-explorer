# Animal Explorer report: Elephant

Image: `data/agent_eval_images/test_row12455.jpg`

## Animal identification

- Predicted animal: **Elephant**
- Classification confidence: 100.0% (threshold 84.0%)
- Top 3 guesses: Elephant 100.0%, Dog 0.0%, Horse 0.0%

## Retrieved animal information

### General description

Elephant. Elephants are very large terrestrial mammals with a muscular trunk, thick skin, column-like legs, and broad ears. The trunk is an extended nose and upper lip used to smell, touch, drink, and manipulate objects. African and Asian elephants differ in ear shape, body proportions, and other features. Tusks are elongated upper incisors and are not present in every individual. [3]

### Habitat

Elephant. Elephants occur in parts of Africa and Asia, depending on species. Different populations live in savannas, forests, grasslands, and mixed habitats. They require access to large quantities of plant food and water and often move over wide areas. Habitat fragmentation and conflict with people can restrict movement and threaten populations. [1]

### Diet

Elephant. Elephants are herbivores that consume grasses, leaves, twigs, bark, roots, and fruit, depending on season and habitat. Because of their large body size they spend much time feeding. The trunk helps gather food and draw water for drinking. Their digestive system processes plant matter, but much consumed material passes through incompletely digested. [2]

### Behavior

Elephant. Elephants have complex social relationships. Many female elephants and calves live in family groups, often led by an experienced adult female. They communicate using vocalizations, body posture, touch, and low-frequency sounds. Elephants can remember travel routes and sources of food or water. Social arrangements differ among populations and species. [5]

### Interesting facts

Elephant. Elephants influence ecosystems by dispersing seeds, moving through vegetation, digging for water, and opening pathways. They are sometimes called ecosystem engineers. Important threats include habitat loss, human-elephant conflict, and poaching. Not all elephants have large visible tusks, and conservation status differs among elephant species. [4]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-06-02 | Habitat and distribution | 0.279 | World Wildlife Fund - Elephants; Encyclopaedia Britannica - Elephant |
| [2] | KB-06-03 | Diet and feeding | 0.323 | World Wildlife Fund - Elephants; Encyclopaedia Britannica - Elephant |
| [3] | KB-06-01 | Identification | 0.325 | World Wildlife Fund - Elephants; Encyclopaedia Britannica - Elephant |
| [4] | KB-06-06 | Ecological role and interesting facts | 0.396 | World Wildlife Fund - Elephants; Encyclopaedia Britannica - Elephant |
| [5] | KB-06-04 | Behavior and communication | 0.420 | World Wildlife Fund - Elephants; Encyclopaedia Britannica - Elephant |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (100.0% >= threshold 84.0%)
- Retrieval status: enough evidence: 5 fitting passage(s) about Elephant (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
