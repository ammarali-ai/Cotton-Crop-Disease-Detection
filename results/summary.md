| Split | Model | Seeds | Val acc % (mean) | Test acc % (mean ± SD) | Test macro-F1 % (mean ± SD) | Test acc % without ORB≥20 | Test acc % without ORB≥15 |
|---|---|---|---|---|---|---|---|
| group | convnext_tiny | 3 | 92.7 | 93.5 ± 2.5 | 93.9 ± 2.4 | 93.5 | 93.6 |
| group | efficientnet_b0 | 3 | 91.4 | 87.8 ± 2.1 | 86.4 ± 2.7 | 87.7 | 87.3 |
| group | random_forest | 1 | 73.2 | 65.5 | 64.2 | 65.4 | 64.4 |
| group | scratch_cnn | 1 | 71.3 | 70.0 | 67.0 | 69.6 | 69.1 |
| group | svm | 1 | 60.7 | 61.0 | 53.3 | 61.1 | 58.9 |
| naive | efficientnet_b0 | 1 | 98.7 | 98.4 | 98.3 | n/a | n/a |
| naive | random_forest | 1 | 86.5 | 84.6 | 84.9 | n/a | n/a |
| naive | svm | 1 | 70.8 | 71.8 | 69.9 | n/a | n/a |

Final model (chosen on validation only): **convnext_tiny**
