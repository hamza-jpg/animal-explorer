# Animal Explorer report: Sheep

Image: `data/agent_eval_images/test_row16461.jpg`

## Animal identification

- Predicted animal: **Sheep**
- Classification confidence: 100.0% (threshold 84.0%)
- Top 3 guesses: Sheep 100.0%, Dog 0.0%, Cow 0.0%

## Retrieved animal information

### General description

Sheep. Domestic sheep are medium-sized hoofed mammals in the family Bovidae. They commonly have a woolly coat, a short tail, and cloven hooves. Some breeds have horns while others are naturally hornless. Sheep are related to goats but are a different domestic species. The appearance of sheep varies according to breed and whether the fleece has been shorn. [4]

### Habitat

Sheep. Sheep are raised in pastures, grasslands, hills, and farms across many climatic regions. They are often managed in flocks and may graze on terrain less suitable for some other livestock. Sheep need forage, clean water, shelter, and protection from predators and weather extremes. Land management influences pasture quality and animal health. [2]

### Diet

Sheep. Sheep are herbivorous ruminants. Their diet usually includes pasture grasses, hay, and other forage plants. Microbes in the rumen help digest plant fibers, and sheep chew cud after regurgitating partially digested feed. Nutritional needs depend on growth stage, pregnancy, lactation, and forage conditions. [3]

### Behavior

Sheep. Sheep are highly social animals that tend to stay together in groups. Their flocking behavior provides protection and makes coordinated movement possible. Sheep communicate through bleats and body posture, and they recognize familiar flock members. They may be cautious around unfamiliar objects, sudden movement, or predators. [1]

### Interesting facts

Sheep. A female sheep is a ewe, a male is a ram, and a young sheep is a lamb. Pregnancy lasts about five months. Ewes may produce one or more lambs depending on breed, age, and conditions. Lambs nurse and gradually begin grazing as they grow. Sheep breeds differ in growth rates, wool production, and reproductive traits. [5]
Sheep. People raise sheep for wool, meat, milk, and land management. Wool is a natural fiber that can be spun or woven into textiles. Grazing sheep can shape plant communities; effects depend on stocking pressure and habitat. Sheep are an example of how domestication and selective breeding create diverse physical and production traits. [6]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-08-04 | Behavior and communication | 0.266 | Encyclopaedia Britannica - Sheep; University of Minnesota Extension - Sheep |
| [2] | KB-08-02 | Habitat and distribution | 0.295 | Encyclopaedia Britannica - Sheep; University of Minnesota Extension - Sheep |
| [3] | KB-08-03 | Diet and feeding | 0.324 | Encyclopaedia Britannica - Sheep; University of Minnesota Extension - Sheep |
| [4] | KB-08-01 | Identification | 0.337 | Encyclopaedia Britannica - Sheep; University of Minnesota Extension - Sheep |
| [5] | KB-08-05 | Life cycle and reproduction | 0.369 | Encyclopaedia Britannica - Sheep; University of Minnesota Extension - Sheep |
| [6] | KB-08-06 | Ecological role and interesting facts | 0.402 | Encyclopaedia Britannica - Sheep; University of Minnesota Extension - Sheep |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (100.0% >= threshold 84.0%)
- Retrieval status: enough evidence: 6 fitting passage(s) about Sheep (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
