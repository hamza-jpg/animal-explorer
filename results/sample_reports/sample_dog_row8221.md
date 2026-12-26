# Animal Explorer report: Dog

Image: `data/agent_eval_images/test_row8221.jpg`

## Animal identification

- Predicted animal: **Dog**
- Classification confidence: 100.0% (threshold 84.0%)
- Top 3 guesses: Dog 100.0%, Horse 0.0%, Spider 0.0%

## Retrieved animal information

### General description

Dog. The domestic dog is a mammal in the family Canidae and is closely related to wolves. Dogs have four legs, fur or hair, a keen sense of smell, and teeth adapted for a varied animal-based diet. Breeds differ markedly in height, body build, ear shape, muzzle length, and coat. A single visual category called dog can therefore contain large variation. [1]

### Habitat

Dog. Dogs live alongside humans around the world in cities, villages, farms, and rural settlements. Working dogs may be found in fields, mountainous terrain, or specialized service settings. Their needs include shelter, food, clean water, movement, and social interaction. Feral and free-ranging dogs exist in some regions, but most domestic dogs are directly or indirectly associated with people. [2]

### Diet

Dog. Domestic dogs are generally flexible eaters and can digest a mix of animal and plant-derived ingredients when their diets are nutritionally complete. Their nutritional needs differ from those of obligate carnivores such as cats. Dogs should receive balanced food suitable for their age and health. Some human foods and substances are unsafe for dogs. [3]

### Behavior

Dog. Dogs use barking, whining, posture, facial expressions, tail movement, scent, and body orientation to communicate. They can learn associations between cues and rewards, enabling training for companionship and work. Some breeds have strong herding, retrieving, guarding, or tracking tendencies, but individual temperament also depends on experience and environment. [4]

### Interesting facts

Dog. Dogs assist people in companionship, search-and-rescue, guiding, detection, herding, and many other tasks. Their sense of smell is especially developed, which supports scent-based work. Dogs are highly diverse because of selective breeding. Responsible ownership includes training, veterinary care, exercise, and prevention of unwanted impacts on wildlife. [5]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-05-01 | Identification | 0.366 | Encyclopaedia Britannica - Dog; American Kennel Club - Dog Breeds |
| [2] | KB-05-02 | Habitat and distribution | 0.409 | Encyclopaedia Britannica - Dog; American Kennel Club - Dog Breeds |
| [3] | KB-05-03 | Diet and feeding | 0.428 | Encyclopaedia Britannica - Dog; American Kennel Club - Dog Breeds |
| [4] | KB-05-04 | Behavior and communication | 0.443 | Encyclopaedia Britannica - Dog; American Kennel Club - Dog Breeds |
| [5] | KB-05-06 | Ecological role and interesting facts | 0.444 | Encyclopaedia Britannica - Dog; American Kennel Club - Dog Breeds |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (100.0% >= threshold 84.0%)
- Retrieval status: enough evidence: 5 fitting passage(s) about Dog (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
