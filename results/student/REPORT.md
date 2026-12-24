# Student distillation

Four students, one architecture, one recipe. They differ only in the
distillation term: b0 uses L_task only, b2a adds mass plus geometry,
b2b adds density plus semantics plus the train-time aux head, and b3
uses both paths.

Every student reads one overhead RGB image at test time: no depth, no
ingredient names, no USDA table, no monocular depth network, and no
teacher. Teacher targets come only from the v4 T_multi whose Q0 passed.
Reported metrics use the EMA weights.

Recipe: ConvNeXt-Small, 384x384, 60 epochs, AdamW, cosine, batch 32,
DropPath 0.2, RGB-only ColorJitter, Mixup 0.2, EMA 0.999.
Frozen coefficients: mass 0.5, geo 0.1, density 0.5, sem 0.1, aux 0.2.

Parameter counts: b0 50687205, b2a 50687205, b2b 51114000, b3 51114000.

Train metrics are not a gate.

## Train metrics

Eval mode, no augmentation, kept official train plates.

### MAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| b0 | 29.6207 | 2.5632 | 4.1774 | 3.4297 | 22.2177 |
| b2a | 31.7798 | 2.6862 | 4.6428 | 3.6422 | 22.2609 |
| b2b | 33.5699 | 2.9785 | 5.1021 | 3.9813 | 23.2054 |
| b3 | 33.1274 | 2.9303 | 5.1492 | 4.0269 | 21.6133 |

### Dataset PMAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| b0 | 11.6230 | 20.1832 | 21.6035 | 18.9525 | 10.1897 |
| b2a | 12.4703 | 21.1519 | 24.0103 | 20.1267 | 10.2095 |
| b2b | 13.1727 | 23.4532 | 26.3861 | 22.0006 | 10.6426 |
| b3 | 12.9991 | 23.0736 | 26.6294 | 22.2522 | 9.9124 |

## Official holdout

Split `official_depth_test`, n=507, groups=507.
Eval mode, no augmentation. One read for this step, covering all four students.
Plate nutrition is predicted mass times predicted density.

### MAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| b0 | 47.9003 | 3.6280 | 5.6141 | 5.4773 | 29.0645 |
| b2a | 49.1306 | 3.7638 | 5.9319 | 5.4261 | 29.0273 |
| b2b | 48.8139 | 4.0650 | 6.2391 | 5.6266 | 29.6592 |
| b3 | 48.9027 | 3.8472 | 6.4368 | 5.7167 | 27.8945 |

### Dataset PMAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| b0 | 18.7501 | 28.2759 | 28.5216 | 31.3369 | 14.6414 |
| b2a | 19.2317 | 29.3344 | 30.1363 | 31.0444 | 14.6226 |
| b2b | 19.1077 | 31.6820 | 31.6968 | 32.1914 | 14.9410 |
| b3 | 19.1425 | 29.9843 | 32.7015 | 32.7068 | 14.0520 |

### Per-plate PMAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| b0 | 27.0053 | 106.8767 | 85.6619 | 51.4524 | 20.2792 |
| b2a | 27.0291 | 105.2425 | 86.3311 | 52.6224 | 21.5655 |
| b2b | 26.8198 | 125.1282 | 96.8439 | 58.8057 | 21.0537 |
| b3 | 27.6613 | 123.9102 | 97.1718 | 60.1728 | 20.1595 |

### Q1: B3 against the plain RGB student

Each row is the 95% plate-grouped CI of (b3 - b0).
An interval counts only when its upper end is strictly below 0.

| Nutrient | Metric | Lo | Hi | Below 0 |
|---|---|---:|---:|---|
| energy | mae | -0.876764 | 2.916614 | no |
| energy | dataset_pmae | -0.340766 | 1.154392 | no |
| energy | plate_pmae | -1.331041 | 2.423677 | no |
| fat | mae | 0.057752 | 0.389183 | no |
| fat | dataset_pmae | 0.448623 | 2.988908 | no |
| fat | plate_pmae | 5.374075 | 30.816630 | no |
| carb | mae | 0.605591 | 1.045577 | no |
| carb | dataset_pmae | 3.114705 | 5.286012 | no |
| carb | plate_pmae | 3.879467 | 18.947153 | no |
| protein | mae | -0.022103 | 0.504836 | no |
| protein | dataset_pmae | -0.126155 | 2.962188 | no |
| protein | plate_pmae | 5.085612 | 12.722641 | no |

Intervals below zero: 0 / 12.
Q1: `q1_fail_stop_wait_triste`.

### Q2: B3 against each single-sided student

#### b3 - b2a

| Nutrient | Metric | Lo | Hi | Below 0 |
|---|---|---:|---:|---|
| energy | mae | -2.051612 | 1.690535 | no |
| energy | dataset_pmae | -0.769997 | 0.667547 | no |
| energy | plate_pmae | -1.378858 | 2.498276 | no |
| fat | mae | -0.050081 | 0.231849 | no |
| fat | dataset_pmae | -0.392110 | 1.785360 | no |
| fat | plate_pmae | 6.929140 | 32.759804 | no |
| carb | mae | 0.330771 | 0.678919 | no |
| carb | dataset_pmae | 1.686591 | 3.462856 | no |
| carb | plate_pmae | 5.595334 | 16.844689 | no |
| protein | mae | 0.064820 | 0.519715 | no |
| protein | dataset_pmae | 0.368803 | 3.001766 | no |
| protein | plate_pmae | 4.495997 | 10.765047 | no |

Intervals below zero: 0 / 12.

#### b3 - b2b

| Nutrient | Metric | Lo | Hi | Below 0 |
|---|---|---:|---:|---|
| energy | mae | -1.536357 | 1.914735 | no |
| energy | dataset_pmae | -0.609688 | 0.736951 | no |
| energy | plate_pmae | -0.670862 | 2.318372 | no |
| fat | mae | -0.354023 | -0.090387 | yes |
| fat | dataset_pmae | -2.760059 | -0.720168 | yes |
| fat | plate_pmae | -13.379221 | 13.740392 | no |
| carb | mae | 0.041680 | 0.355692 | no |
| carb | dataset_pmae | 0.211541 | 1.809227 | no |
| carb | plate_pmae | -4.331492 | 5.302777 | no |
| protein | mae | -0.062235 | 0.238208 | no |
| protein | dataset_pmae | -0.354380 | 1.352172 | no |
| protein | plate_pmae | -1.441716 | 4.331823 | no |

Intervals below zero: 2 / 12.

Q2: `q2_fail_stop_wait_triste`.

### Mass intervals (recorded, not a gate)

#### b3 - b0

| Metric | Lo | Hi | Below 0 |
|---|---:|---:|---|
| mae | -2.529993 | 0.197583 | no |
| dataset_pmae | -1.276292 | 0.102796 | no |
| plate_pmae | -1.565551 | 1.234155 | no |

#### b3 - b2a

| Metric | Lo | Hi | Below 0 |
|---|---:|---:|---|
| mae | -2.233108 | 0.043265 | no |
| dataset_pmae | -1.126466 | 0.022352 | no |
| plate_pmae | -5.354811 | 0.990655 | no |

#### b3 - b2b

| Metric | Lo | Hi | Below 0 |
|---|---:|---:|---|
| mae | -3.018674 | -0.546723 | yes |
| dataset_pmae | -1.470772 | -0.281452 | yes |
| plate_pmae | -1.908778 | 0.171564 | no |

### Stopping

Q1 `q1_fail_stop_wait_triste`, Q2 `q2_fail_stop_wait_triste`.
Both questions stop here: False.
No absolute PMAE line is set on the student step, no external test,
and no efficiency or speed claim. Plan B stays locked.

