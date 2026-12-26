# Animal Explorer report: Squirrel

Image: `data/agent_eval_images/test_row22279.jpg`

## Animal identification

- Predicted animal: **Squirrel**
- Classification confidence: 99.8% (threshold 84.0%)
- Top 3 guesses: Squirrel 99.8%, Chicken 0.2%, Dog 0.0%

## Retrieved animal information

### General description

Squirrel. Squirrels are rodents in the family Sciuridae. Many familiar tree squirrels have bushy tails, sharp claws, prominent front incisors, and agile bodies adapted for climbing. The family also contains ground squirrels and flying squirrels. Size, coloration, and tail shape differ greatly among species, so not all squirrels resemble a typical city tree squirrel. [2]

### Habitat

Squirrel. Squirrels live in forests, woodlands, grasslands, parks, gardens, and other habitats depending on species. Tree squirrels often nest in branches or cavities, while ground squirrels use burrows. Many squirrels can live near human settlements where trees and food are available. Distribution varies by species across several continents. [4]

### Diet

Squirrel. Many squirrels eat nuts, seeds, fruits, buds, fungi, and other plant materials. Some also eat insects, eggs, or other animal matter. Tree squirrels may bury or hide food in multiple locations for later use, a behavior called caching. Their incisors continue growing and are worn down by gnawing. [5]

### Behavior

Squirrel. Squirrels use their tails for balance, communication, and sometimes warmth. Tree squirrels climb and leap between branches; ground squirrels spend more time on the ground, and flying squirrels glide using skin membranes rather than powered flight. Some squirrels produce alarm calls when they detect predators. Activity schedules differ by species. [3]

### Interesting facts

Squirrel. Squirrels are mammals that give birth to live young. Mothers usually care for offspring in nests or burrows until they can feed and move independently. Breeding seasons, litter sizes, and development times vary with species and local conditions. Young squirrels learn foraging and movement skills as they mature. [1]
Squirrel. Squirrels can disperse seeds by forgetting some of the nuts they cache, which may allow trees to grow in new locations. They are prey for birds of prey, snakes, and carnivorous mammals. Not every squirrel hibernates: behavior depends on species, and some stay active through winter. Flying squirrels glide but do not flap like birds. [6]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-10-05 | Life cycle and reproduction | 0.317 | Encyclopaedia Britannica - Squirrel; National Wildlife Federation - Squirrels |
| [2] | KB-10-01 | Identification | 0.326 | Encyclopaedia Britannica - Squirrel; National Wildlife Federation - Squirrels |
| [3] | KB-10-04 | Behavior and adaptations | 0.332 | Encyclopaedia Britannica - Squirrel; National Wildlife Federation - Squirrels |
| [4] | KB-10-02 | Habitat and distribution | 0.335 | Encyclopaedia Britannica - Squirrel; National Wildlife Federation - Squirrels |
| [5] | KB-10-03 | Diet and feeding | 0.341 | Encyclopaedia Britannica - Squirrel; National Wildlife Federation - Squirrels |
| [6] | KB-10-06 | Ecological role and interesting facts | 0.375 | Encyclopaedia Britannica - Squirrel; National Wildlife Federation - Squirrels |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (99.8% >= threshold 84.0%)
- Retrieval status: enough evidence: 6 fitting passage(s) about Squirrel (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
