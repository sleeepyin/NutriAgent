# DiGI-Nutri v4 teacher

One new ConvNeXt-Small RGB baseline, then one residual-Atwater T_multi.
DropPath 0.2, RGB ColorJitter, Mixup 0.2, and EMA 0.999 are on.
T_multi adds a zero-initialized bidirectional gate.
Reported metrics use the EMA weights.
The comparator is that new B1. Mass times density stays the plate estimate.
Energy density is 9 fat + 4 carb + 4 protein plus a learned residual.
The residual penalty is the frozen 0.1 SmoothL1 term. Labels are not forced onto Atwater.
Train metrics are not a gate. Student training was not started.
docs/STATUS.md and README.md were not edited.

B1 parameters: 49849701.
T_multi parameters: 63044902.

## Train metrics

Eval mode, no augmentation, kept official train plates.
A train advantage is not a Q0 pass.

### MAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| B1 | 35.5381 | 2.9199 | 5.0047 | 3.9389 | 30.2479 |
| T_multi | 19.5812 | 1.3650 | 2.2439 | 1.5870 | 15.5983 |

## Official holdout

Split `official_depth_test`, n=507, groups=507.
Eval mode, no augmentation. This file is the single holdout read.
Plate nutrition is predicted mass times predicted density.
The B1 column is the ConvNeXt-Small baseline trained in this round.

### MAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| B1 | 51.6661 | 3.7318 | 6.2930 | 5.7164 | 34.4460 |
| T_multi | 40.9489 | 2.7572 | 4.0379 | 3.5741 | 24.2492 |

### Dataset PMAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| B1 | 20.2242 | 29.0852 | 31.9708 | 32.7048 | 17.3524 |
| T_multi | 16.0290 | 21.4888 | 20.5141 | 20.4482 | 12.2157 |

### Per-plate PMAE

| Model | Energy | Fat | Carb | Protein | Mass |
|---|---:|---:|---:|---:|---:|
| B1 | 28.8164 | 117.5049 | 103.0914 | 56.4859 | 22.1518 |
| T_multi | 19.2504 | 37.6957 | 33.7012 | 34.8051 | 24.0468 |

### Relative gate

Each row is the 95% plate-grouped CI of (T_multi - this round's B1).
An interval is below zero only when its upper end is strictly below 0.
Mass is recorded after this table and is not one of the 12.

| Nutrient | Metric | Lo | Hi | Below 0 |
|---|---|---:|---:|---|
| energy | mae | -14.789989 | -6.406401 | yes |
| energy | dataset_pmae | -5.819386 | -2.521397 | yes |
| energy | plate_pmae | -12.367923 | -6.915287 | yes |
| fat | mae | -1.281722 | -0.657457 | yes |
| fat | dataset_pmae | -10.168880 | -5.021894 | yes |
| fat | plate_pmae | -98.343747 | -62.591138 | yes |
| carb | mae | -2.671420 | -1.853520 | yes |
| carb | dataset_pmae | -13.458610 | -9.483417 | yes |
| carb | plate_pmae | -101.364714 | -42.819458 | yes |
| protein | mae | -2.661998 | -1.673993 | yes |
| protein | dataset_pmae | -14.960349 | -9.653023 | yes |
| protein | plate_pmae | -30.020547 | -14.761474 | yes |

Intervals below zero: 12 / 12.
Relative gate: pass.

### Mass intervals (not a pass condition)

| Metric | Lo | Hi | Below 0 |
|---|---:|---:|---|
| mae | -12.975672 | -7.877785 | yes |
| dataset_pmae | -6.301315 | -4.107747 | yes |
| plate_pmae | -4.277442 | 12.219796 | no |

### Absolute gate

Dataset PMAE only, strictly below the same-split DPF point estimates.
The energy dataset PMAE interval against DPF must also lie below 0.
Swin-Nutrition is recorded and is not a pass condition.

T_multi energy dataset PMAE: 16.0290 (limit 18.3073).
Mean of energy, mass, fat, carb, and protein: 18.1392 (limit 21.4934).
Absolute gate: pass.

Verdict: `q0_pass_stop_wait_triste`.

The run stops on this verdict. Student training stays locked.

