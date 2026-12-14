"""Freeze the student step before any training run.

Everything that could be mistaken for a holdout-tuned choice is written here:
the recipe, the five distillation coefficients, the student parameter counts,
and the Q1/Q2 rule. The file is written once and its digest is stamped into
every student checkpoint, so a later edit cannot be mistaken for the same run.
"""

from __future__ import annotations

import json
from pathlib import Path

from digi_nutri import student_protocol as sp
from digi_nutri.models import count_parameters
from digi_nutri.student_models import build_student, _check_recipe


def measured_params(init_mass: float, init_density: list[float]) -> dict[str, int]:
    counts = {}
    for kind in sp.KINDS:
        model = build_student(kind, init_mass, init_density, False, sp.AUX_CLASSES)
        counts[kind] = count_parameters(model)
        del model
    return counts


def assert_matches_protocol(config: dict) -> None:
    snap = sp.snapshot()
    for key, value in snap.items():
        if config.get(key) != value:
            raise RuntimeError(f"frozen student config {key}={config.get(key)!r} != {value!r}")
    counts = config["param_counts"]
    for kind in sp.KINDS:
        if int(counts[kind]) >= sp.PARAM_LIMIT:
            raise RuntimeError(f"student {kind} is at or above the {sp.PARAM_LIMIT} limit")
    if counts[sp.B0] != counts[sp.B2A]:
        raise RuntimeError("B0 and B2a must share one architecture and parameter count")
    if counts[sp.B2B] != counts[sp.B3]:
        raise RuntimeError("B2b and B3 must share one architecture and parameter count")
    if counts[sp.B2B] <= counts[sp.B0]:
        raise RuntimeError("the aux head must add parameters over the plain student")
    if config["hard_atwater"] is not False:
        raise RuntimeError("hard Atwater stays off")


def teacher_block() -> dict:
    path = Path(sp.TEACHER_CONFIG)
    if not path.exists():
        raise RuntimeError("the frozen v4 teacher config is missing")
    teacher = json.loads(path.read_text())
    required = ("cache_dir", "sigma_mean", "sigma_mass", "init_mass", "init_density", "vocab_size")
    missing = [key for key in required if key not in teacher]
    if missing:
        raise RuntimeError(f"the frozen teacher config is missing {missing}")
    return teacher


def build_frozen_config(root: Path) -> dict:
    _check_recipe()
    teacher = teacher_block()
    if int(teacher["vocab_size"]) != sp.AUX_CLASSES + 1:
        raise RuntimeError("the aux width does not match the frozen vocabulary size")
    counts = measured_params(float(teacher["init_mass"]), list(teacher["init_density"]))
    config = sp.snapshot()
    config.update(
        {
            "param_counts": counts,
            "teacher": teacher,
            "teacher_config": sp.TEACHER_CONFIG,
            "teacher_checkpoint": sp.TEACHER_CHECKPOINT,
            "rgb_root": sp.RGB_ROOT,
            "depth_root": sp.DEPTH_ROOT,
            "cache_dir": teacher["cache_dir"],
            "vocab_size": int(teacher["vocab_size"]),
            "n_train": 2754,
            "n_test": 507,
            "n_test_groups": 507,
            "train_exclusions": teacher["train_exclusions"],
            "augmentation": {
                "train_only": True,
                "geometric": "shared dihedral draw, 0/90/180/270 plus hflip and vflip",
                "color_jitter": "rgb only, brightness/contrast/saturation 0.2, hue 0.05",
                "mixup_alpha": sp.MIXUP_ALPHA,
                "ema_decay": sp.EMA_DECAY,
                "eval": "identity, EMA weights",
                "student_sees": "RGB only",
            },
            "holdout_reads": 1,
        }
    )
    assert_matches_protocol(config)
    path = root / sp.FROZEN_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return config


def load_frozen_config(root: Path) -> dict:
    path = root / sp.FROZEN_PATH
    if not path.exists():
        raise RuntimeError("the frozen student config is missing; freeze it before training")
    config = json.loads(path.read_text())
    assert_matches_protocol(config)
    return config
