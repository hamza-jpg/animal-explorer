# Animal Explorer report: Butterfly

Image: `data/agent_eval_images/test_row34.jpg`

## Animal identification

- Predicted animal: **Butterfly**
- Classification confidence: 100.0% (threshold 84.0%)
- Top 3 guesses: Butterfly 100.0%, Spider 0.0%, Squirrel 0.0%

## Retrieved animal information

### General description

Butterfly. A butterfly is a winged insect related to moths. Adult butterflies typically have two pairs of wings, six legs, a three-part body, and antennae with enlarged tips. Their wings are covered in tiny scales that create colors and patterns. Different species can look very different in size, wing shape, and coloration. [3]

### Habitat

Butterfly. Butterflies occur in a wide range of terrestrial habitats, including gardens, meadows, grasslands, woodland edges, mountains, and tropical forests. A habitat must support both adults and caterpillars. Adults often need nectar-producing flowers, while the larvae depend on specific host plants. Butterfly diversity differs greatly across regions and climates. [1]

### Diet

Butterfly. Many adult butterflies drink flower nectar using a long, coiled mouthpart called a proboscis. Some also obtain nutrients from rotting fruit, tree sap, or damp soil. Caterpillars usually chew leaves or other plant tissues, and particular species may depend on a small set of host plants. Adult and larval diets are therefore often different. [6]

### Behavior

Butterfly. Butterflies frequently bask in sunlight to warm their bodies before flight. Wing colors can aid camouflage, warning, or mate recognition. Some species migrate long distances; others remain within small areas. Butterflies detect environmental cues through their eyes and antennae. Not every butterfly migrates or has bright wings. [4]

### Interesting facts

Butterfly. Many butterflies visit flowers and may contribute to pollination. Their caterpillars provide food for birds and other animals, while adults are prey for many predators. Changes in butterfly populations can help researchers notice changes in local environments. The diversity of wing patterns reflects different evolutionary adaptations. [2]
Butterfly. Butterflies undergo complete metamorphosis with four stages: egg, larva (caterpillar), pupa (chrysalis), and adult. Females generally lay eggs on or near suitable host plants. Caterpillars grow by feeding and molting; the pupa undergoes major body reorganization before an adult emerges. Timing varies with species, temperature, and season. [5]

## Evidence

| Ref | Record | Topic | Distance | Sources |
| --- | --- | --- | --- | --- |
| [1] | KB-01-02 | Habitat and distribution | 0.237 | Australian Museum - Lepidoptera; BBC Earth - Butterfly facts |
| [2] | KB-01-06 | Ecological role and interesting facts | 0.271 | Australian Museum - Lepidoptera; BBC Earth - Butterfly facts |
| [3] | KB-01-01 | Identification | 0.277 | Australian Museum - Lepidoptera; BBC Earth - Butterfly facts |
| [4] | KB-01-04 | Behavior and adaptations | 0.322 | Australian Museum - Lepidoptera; BBC Earth - Butterfly facts |
| [5] | KB-01-05 | Life cycle and reproduction | 0.328 | Australian Museum - Lepidoptera; BBC Earth - Butterfly facts |
| [6] | KB-01-03 | Diet and feeding | 0.332 | Australian Museum - Lepidoptera; BBC Earth - Butterfly facts |

Distance is the cosine distance between the search question and the passage (0 = same meaning; passages farther than 0.6 are not used).

## System information

- Classification status: confident (100.0% >= threshold 84.0%)
- Retrieval status: enough evidence: 6 fitting passage(s) about Butterfly (need 2), 1 search attempt(s) of 2
- Report status: success
- Workflow path: classify_image -> check_prediction -> retrieve_information -> check_evidence -> generate_report -> finish
- Warnings:
  - A confident answer can still be wrong: on the test set some mistakes were made with almost 100% confidence. The facts describe the predicted animal, so they are only right for this photo if the prediction is right.
