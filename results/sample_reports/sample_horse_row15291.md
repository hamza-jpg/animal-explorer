# Animal Explorer report: Horse

Image: `data/agent_eval_images/test_row15291.jpg`

## Animal identification

- Predicted animal: **Horse**
- Classification confidence: 100.0% (threshold 84.0%)
- Top 3 guesses: Horse 100.0%, Dog 0.0%, Elephant 0.0%

## Retrieved animal information

### General description

Horse. The horse is a large hoofed mammal in the family Equidae. It has a long neck, a mane, strong legs, and one main weight-bearing hoof on each foot. Horses are adapted for running and have large eyes positioned toward the sides of the head. Body size, coat pattern, and conformation vary among breeds. [1]

### Habitat

Horse. Domestic horses are kept on farms, ranches, pastures, and stables around the world. Feral horse populations also live in some grasslands and dry landscapes. Horses need appropriate forage, water, movement, and protection from hazardous weather. Pasture and stable management affect health, hoof condition, and well-being. [5]

### Diet

Horse. Horses are herbivores that primarily eat grasses, hay, and other fibrous plant materials. Unlike cattle, they are hindgut fermenters: microbes in the cecum and colon help process plant fiber. Horses typically feed for many hours across the day. Diet changes must be managed carefully because their digestive systems are sensitive to abrupt changes. [3]

### Behavior

Horse. Horses are social animals that often form stable relationships in groups. As prey animals, they are attentive to sights and sounds and may flee perceived danger. They communicate through ear position, tail movement, posture, and vocalizations. Training uses learning and repetition, and handling should account for their size and flight responses. [4]

### Interesting facts

Horse. Horses have been important in transportation, agriculture, sport, and companionship. Their leg anatomy and hooves support efficient movement over open terrain. Horses have a broad field of vision because their eyes are on the sides of the head. Regular hoof care and suitable exercise are essential for domestic horse welfare. [2]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-07-01 | Identification | 0.288 | Encyclopaedia Britannica - Horse; University of Minnesota Extension - Horse Care |
| [2] | KB-07-06 | Ecological role and interesting facts | 0.341 | Encyclopaedia Britannica - Horse; University of Minnesota Extension - Horse Care |
| [3] | KB-07-03 | Diet and feeding | 0.343 | Encyclopaedia Britannica - Horse; University of Minnesota Extension - Horse Care |
| [4] | KB-07-04 | Behavior and communication | 0.381 | Encyclopaedia Britannica - Horse; University of Minnesota Extension - Horse Care |
| [5] | KB-07-02 | Habitat and distribution | 0.394 | Encyclopaedia Britannica - Horse; University of Minnesota Extension - Horse Care |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (100.0% >= threshold 84.0%)
- Retrieval status: enough evidence: 5 fitting passage(s) about Horse (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
