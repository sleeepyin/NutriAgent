"""Frozen student-distillation step, written after the v4 teacher Q0 passed.

The v4 teacher Q0 is recorded as `q0_pass_stop_wait_triste`. docs/STATUS.md
was rewritten once to unlock this step: B0, B2a, B2b, and B3 together.
Everything here is frozen before any student training run. Nothing here is a
function of the 507-plate holdout.

Students read one overhead RGB image only. No depth, no ingredient names, no
USDA table, no monocular depth network, no teacher at test time. Distillation
targets come from this round's v4 `T_multi` and only from it.
"""

from __future__ import annotations

B0 = "b0"  # same student architecture and same L_task + residual term, no distillation
B2A = "b2a"  # mass + geometry distillation
B2B = "b2b"  # density + semantics distillation, plus the train-only aux head
B3 = "b3"  # both paths
DISTILLED = (B2A, B2B, B3)
KINDS = (B0, B2A, B2B, B3)

# Recipe. Identical to this round's ConvNeXt-Small B1 so the only difference
# between the four students is the distillation term.
IMAGE_SIZE = 384
EPOCHS = 60
BATCH_SIZE = 32
OPTIMIZER = "AdamW"
HEAD_LR = 1e-4
BACKBONE_LR = 3e-5
WEIGHT_DECAY = 0.01
ADAM_BETAS = (0.9, 0.999)
SCHEDULER = "cosine"
ETA_MIN = 0.0
DROPOUT_P = 0.3
DROP_PATH_RATE = 0.2
MIXUP_ALPHA = 0.2
EMA_DECAY = 0.999
SEED = 20261125

# Frozen distillation coefficients. Fixed before training, never tuned on the
# holdout, and not a pass condition on their own.
LAMBDA_MASS = 0.5
LAMBDA_GEO = 0.1
LAMBDA_DENSITY = 0.5
LAMBDA_SEM = 0.1
LAMBDA_AUX = 0.2

# Frozen L_task and residual-Atwater terms. Same numbers as the teacher step.
RESIDUAL_LOSS_WEIGHT = 0.1
ATWATER_FAT = 9.0
ATWATER_CARB = 4.0
ATWATER_PRO = 4.0
MASS_FLOOR_G = 5.0
SMOOTH_L1_BETA = 1.0
LOSS_MASS_WEIGHT = 0.5
LOSS_DENSITY_WEIGHT = 0.5

# Student geometry. F_geo^S and F_sem^S are 768-d so the cosine targets match
# the teacher's pooled geometry and semantic features.
TRUNK_CHANNELS = 768
ADAPTER_HIDDEN = 256
HEAD_HIDDEN = 256
RESIDUAL_HIDDEN = 64
PARAM_LIMIT = 70_000_000
AUX_CLASSES = 555  # frozen vocabulary size 556 minus the pad row
MAX_INGREDIENTS = 48

NUTRIENTS = ("energy", "fat", "carb", "protein")
HEADLINE_METRICS = ("mae", "dataset_pmae", "plate_pmae")
N_HEADLINE_INTERVALS = 12

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261125
BOOTSTRAP_CI = (2.5, 97.5)

Q1_PASS = "q1_pass_stop_wait_triste"
Q1_FAIL = "q1_fail_stop_wait_triste"
Q2_PASS = "q2_pass_stop_wait_triste"
Q2_FAIL = "q2_fail_stop_wait_triste"

TEACHER_CHECKPOINT = "outputs/checkpoints/t_multi.pt"
TEACHER_B1_CHECKPOINT = "outputs/checkpoints/b1.pt"
TEACHER_CONFIG = "configs/v4_teacher_frozen.json"
TEACHER_CACHE = "outputs/teacher_cache"
TEACHER_TARGETS = "outputs/teacher_cache/train_targets.npz"

OUTPUT_DIR = "results/student"
FROZEN_PATH = "results/student/frozen_config.json"
TRAIN_METRICS = "results/student/train_metrics.json"
HOLDOUT_METRICS = "results/student/holdout_metrics.json"
PREDICTIONS_TRAIN = "results/student/predictions_train.csv"
PREDICTIONS_HOLDOUT = "results/student/predictions_holdout.csv"
REPORT_PATH = "results/student/REPORT.md"
CHECKPOINT_DIR = "outputs/student_checkpoints"
PLATE_GROUPS_PATH = "results/v4_teacher/plate_groups_test.json"
RGB_ROOT = "/home/sdnu/data/nutrition5k/imagery/realsense_overhead"
DEPTH_ROOT = (
    "/home/sdnu/nutriagent_bak/backup/local-worktrees/nutriagent-digi/"
    "data/official_depth/nutrition5k_dataset/imagery/realsense_overhead"
)
META_DIR = "/home/sdnu/data/nutrition5k/metadata"
SPLIT_DIR = "/home/sdnu/data/nutrition5k/dish_ids/splits"
CACHE_DIR = "/home/sdnu/data/cache/digi-v4-height"
VOCAB_PATH = "configs/ingredient_vocab.json"
PHYSICAL_GPU = "1"

PASS_RULE = (
    "Q1: on the official 507-plate holdout, read once for this step, B3 must "
    "be stably better than B0 (the same student architecture trained with "
    "L_task only, no distillation) on energy, fat, carb, and protein for MAE, "
    "dataset PMAE, and per-plate PMAE: all 12 plate-grouped 95% CIs of "
    "(B3 - B0) lie entirely below 0, upper end strictly below 0. Q2: the same "
    "12 intervals of (B3 - B2a) and of (B3 - B2b) must both lie entirely below "
    "0. Mass is recorded only. No absolute PMAE line is set on the student "
    "step: no 13.5/15.5, no 16-17, no cross-split number. Either question "
    "failing stops the run. Student test input is one overhead RGB image."
)


def snapshot() -> dict:
    return {
        "role": "student distillation after the v4 teacher Q0 passed",
        "image_size": IMAGE_SIZE,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": OPTIMIZER,
        "head_lr": HEAD_LR,
        "backbone_lr": BACKBONE_LR,
        "weight_decay": WEIGHT_DECAY,
        "betas": list(ADAM_BETAS),
        "scheduler": SCHEDULER,
        "eta_min": ETA_MIN,
        "dropout_p": DROPOUT_P,
        "drop_path_rate": DROP_PATH_RATE,
        "mixup_alpha": MIXUP_ALPHA,
        "ema_decay": EMA_DECAY,
        "seed": SEED,
        "lambda_mass": LAMBDA_MASS,
        "lambda_geo": LAMBDA_GEO,
        "lambda_density": LAMBDA_DENSITY,
        "lambda_sem": LAMBDA_SEM,
        "lambda_aux": LAMBDA_AUX,
        "mass_distill_scale": "SmoothL1 on M_hat and M_hat_T both divided by the frozen train-set mean mass sigma_M",
        "density_distill_scale": "SmoothL1 in per-gram units, the same scale L_task uses for density",
        "sem_distance": "cosine distance, 1 - cos",
        "residual_loss_weight": RESIDUAL_LOSS_WEIGHT,
        "atwater_fat": ATWATER_FAT,
        "atwater_carb": ATWATER_CARB,
        "atwater_pro": ATWATER_PRO,
        "mass_floor_g": MASS_FLOOR_G,
        "smooth_l1_beta": SMOOTH_L1_BETA,
        "loss_mass_weight": LOSS_MASS_WEIGHT,
        "loss_density_weight": LOSS_DENSITY_WEIGHT,
        "student_trunk": "convnext_small from the frozen ImageNet convnext_small.fb_in1k file",
        "student_inputs": "single overhead RGB only; no depth, no ingredient names, no USDA table",
        "teacher_inputs_at_distillation": "this round's v4 T_multi on RGB-D plus ingredient tokens",
        "energy_density": "9*rho_fat + 4*rho_carb + 4*rho_pro + delta_rho_cal",
        "hard_atwater": False,
        "aux_head": "train-time only multi-label BCE over the frozen vocabulary; dropped at test time",
        "aux_classes": AUX_CLASSES,
        "n_headline_intervals": N_HEADLINE_INTERVALS,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "comparators": {"q1": B0, "q2": [B2A, B2B]},
        "pass_rule": PASS_RULE,
        "q1_pass": Q1_PASS,
        "q1_fail": Q1_FAIL,
        "q2_pass": Q2_PASS,
        "q2_fail": Q2_FAIL,
        "teacher_checkpoint": TEACHER_CHECKPOINT,
        "teacher_config": TEACHER_CONFIG,
        "absolute_gate": "none on the student step; no 13.5/15.5 and no 16-17 line",
        "external_test": "still locked",
        "plan_b": "still locked",
        "distillation_started": True,
    }
