# Animal Explorer report: Spider

Image: `data/agent_eval_images/test_row3852.jpg`

## Animal identification

- Predicted animal: **Spider**
- Classification confidence: 99.6% (threshold 84.0%)
- Top 3 guesses: Spider 99.6%, Butterfly 0.4%, Chicken 0.0%

## Retrieved animal information

### General description

Spider. A spider is an arachnid in the order Araneae, not an insect. Spiders usually have eight walking legs, two main body regions, and an external skeleton. Their mouthparts include fangs, and most have venom used to subdue prey. Eyes, body shape, and color vary widely. Spider silk is produced by specialized glands and released through spinnerets. [2]

### Habitat

Spider. Spiders are found in forests, grasslands, deserts, wetlands, gardens, houses, and many other environments. Different species live in leaf litter, soil, vegetation, webs, burrows, or crevices. Many spiders choose locations with suitable prey and shelter. Their distribution is broad, but individual species can have narrow habitat needs. [1]

### Diet

Spider. Most spiders are predators that eat insects or other small invertebrates. Some species catch prey with sticky webs, while others stalk, ambush, or chase prey. Spiders generally immobilize or break down food with venom and digestive fluids before ingestion. There are exceptions to common feeding patterns, but plant-eating is unusual among spiders. [4]

### Behavior

Spider. All spiders make silk, but not every spider builds a prey-catching web. Silk may be used for safety lines, egg sacs, shelters, or dispersal. Some spiders detect movement through vibrations; jumping spiders rely heavily on vision. Many species avoid people. Only a small minority are medically important to humans, so identification should not be based on fear alone. [6]

### Interesting facts

Spider. Spiders help regulate populations of insects and other small animals, making them important predators in food webs. Spider silk combines flexibility and strength, making it a subject of biomaterials research. Arachnids and insects are both arthropods, but spiders have eight legs whereas adult insects have six. [3]
Spider. Spiders lay eggs, often protected by silk egg sacs. Young spiders hatch and grow through a series of molts because their exoskeleton cannot expand continuously. Some mothers guard eggs or young, while others provide little parental care. Development time and lifespan vary greatly by species and environmental conditions. [5]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-09-02 | Habitat and distribution | 0.279 | Australian Museum - Spiders; BBC Earth - Spider facts |
| [2] | KB-09-01 | Identification | 0.318 | Australian Museum - Spiders; BBC Earth - Spider facts |
| [3] | KB-09-06 | Ecological role and interesting facts | 0.326 | Australian Museum - Spiders; BBC Earth - Spider facts |
| [4] | KB-09-03 | Diet and feeding | 0.342 | Australian Museum - Spiders; BBC Earth - Spider facts |
| [5] | KB-09-05 | Life cycle and reproduction | 0.419 | Australian Museum - Spiders; BBC Earth - Spider facts |
| [6] | KB-09-04 | Behavior and adaptations | 0.419 | Australian Museum - Spiders; BBC Earth - Spider facts |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (99.6% >= threshold 84.0%)
- Retrieval status: enough evidence: 6 fitting passage(s) about Spider (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
