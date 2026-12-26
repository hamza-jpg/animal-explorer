# Animal Explorer report: Cow

Image: `data/agent_eval_images/test_row5937.jpg`

## Animal identification

- Predicted animal: **Cow**
- Classification confidence: 100.0% (threshold 84.0%)
- Top 3 guesses: Cow 100.0%, Horse 0.0%, Dog 0.0%

## Retrieved animal information

### General description

Cow. Cattle are large domesticated hoofed mammals in the family Bovidae. The term cow usually means an adult female, while bull means an adult male; everyday image labels often use cow for cattle generally. Cattle have cloven hooves, broad muzzles, and some breeds have horns. Body shape and coat coloration differ widely among breeds. [2]

### Habitat

Cow. Domestic cattle are raised in grasslands, pastures, ranches, farms, and managed feeding systems across many world regions. Their living conditions depend on climate and husbandry. Cattle need access to clean water, sufficient feed, appropriate shelter, and space. Managed grazing can affect vegetation and soil, depending on stocking levels and land management. [4]

### Diet

Cow. Cattle are herbivorous ruminants that primarily eat grasses, hay, and other plant-based feeds. Their digestive system includes a four-compartment stomach, including the rumen, where microbes break down fibrous plant material. Cattle regurgitate and rechew partially digested food, a behavior called chewing cud. Ruminant digestion allows them to use roughage humans cannot directly digest. [3]

### Behavior

Cow. Cattle are social mammals and often live in groups. They communicate through vocalizations, posture, and contact with other cattle. Grazing, resting, and cud-chewing occupy substantial parts of their day. Their senses help them detect movement and environmental changes. Behavioral needs and stress can be affected by handling practices. [1]

### Interesting facts

Cow. Cattle are important in agriculture for milk, meat, hides, and, in some regions, draft work. The rumen contains a complex microbial community that helps digest cellulose. Cattle production has environmental impacts, including land use and methane emissions. Sustainable management requires balancing animal welfare, food production, and environmental goals. [5]
Cow. A female cow typically gives birth to one calf after a gestation of roughly nine months, although twins can occur. The calf initially depends on milk and gradually begins consuming other feeds. Cattle grow through juvenile stages before becoming mature adults. Reproductive timing, milk production, and growth depend strongly on breed and management. [6]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-04-04 | Behavior and adaptations | 0.327 | Encyclopaedia Britannica - Cattle; FAO - Cattle |
| [2] | KB-04-01 | Identification | 0.331 | Encyclopaedia Britannica - Cattle; FAO - Cattle |
| [3] | KB-04-03 | Diet and feeding | 0.383 | Encyclopaedia Britannica - Cattle; FAO - Cattle |
| [4] | KB-04-02 | Habitat and distribution | 0.384 | Encyclopaedia Britannica - Cattle; FAO - Cattle |
| [5] | KB-04-06 | Ecological role and interesting facts | 0.405 | Encyclopaedia Britannica - Cattle; FAO - Cattle |
| [6] | KB-04-05 | Life cycle and reproduction | 0.423 | Encyclopaedia Britannica - Cattle; FAO - Cattle |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (100.0% >= threshold 84.0%)
- Retrieval status: enough evidence: 6 fitting passage(s) about Cow (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
