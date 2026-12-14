"""Write this round's teacher targets once, before any student training.

The teacher is the v4 `T_multi` whose holdout Q0 already passed. Its EMA
weights are read from the frozen teacher checkpoint, and the teacher runs in
eval mode with no augmentation over the 2754 kept training plates. The stored
targets are:

    mass_t      predicted plate mass in grams
    density_t   predicted per-gram density, energy first then the three macros
    f_geo_t     pooled geometry feature entering the mass head
    f_sem_t     pooled semantic feature entering the density head

Only training plates are cached. The 507-plate holdout never passes through the
teacher here, so nothing about the holdout leaks into the student targets.
Ingredient multi-hot rows come from the frozen vocabulary and are used only as
train-time aux labels, never as a model input.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from digi_nutri.data import PlateDataset
from digi_nutri.engine import config_digest, make_loader, sha256_file
from digi_nutri.metadata import load_dish_table
from digi_nutri.models import build_tmulti, count_parameters
from digi_nutri.splits import audit_split, read_id_file
from digi_nutri import student_protocol as sp


def multihot_from_record(record: dict, aux_classes: int) -> np.ndarray:
    hot = np.zeros(aux_classes, dtype=np.float32)
    for token, valid in zip(record["name_ids"], record["ing_mask"]):
        if not valid:
            continue
        token = int(token)
        if token <= 0:
            continue
        if token - 1 >= aux_classes:
            raise RuntimeError(f"token {token} is above the aux width {aux_classes}")
        hot[token - 1] = 1.0
    return hot


def build_teacher(config: dict, device: torch.device) -> torch.nn.Module:
    model = build_tmulti(
        float(config["init_mass"]),
        list(config["init_density"]),
        int(config["vocab_size"]),
        pretrained_height=False,
        enforce_count=True,
    )
    saved = torch.load(sp.TEACHER_CHECKPOINT, map_location="cpu", weights_only=False)
    if int(saved["epoch"]) != int(config["epochs"]):
        raise RuntimeError("teacher checkpoint is not a finished 60-epoch run")
    if saved.get("config_sha256") != config_digest(sp.TEACHER_CONFIG):
        raise RuntimeError("teacher checkpoint does not match the frozen v4 teacher config")
    model.load_state_dict(saved["ema"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def train_ids() -> list[str]:
    audit = audit_split(
        read_id_file(Path(sp.SPLIT_DIR) / "depth_train_ids.txt"),
        read_id_file(Path(sp.SPLIT_DIR) / "depth_test_ids.txt"),
        sp.RGB_ROOT,
        sp.DEPTH_ROOT,
    )
    return audit.train_ids


def load_teacher_config() -> dict:
    return json.loads(Path(sp.TEACHER_CONFIG).read_text())


def dish_table() -> dict:
    return load_dish_table(
        Path(sp.META_DIR) / "dish_metadata_cafe1.csv",
        Path(sp.META_DIR) / "dish_metadata_cafe2.csv",
    )


@torch.no_grad()
def write_teacher_targets(config: dict, records: list[dict], device: torch.device) -> dict:
    path = Path(sp.TEACHER_TARGETS)
    path.parent.mkdir(parents=True, exist_ok=True)
    teacher = build_teacher(config, device)
    dataset = PlateDataset(records, train=False, cache_dir=config["cache_dir"], load_height=True)
    loader = make_loader(dataset, int(config["batch_size"]), train=False, seed=sp.SEED)

    order: list[str] = []
    mass_t: list[np.ndarray] = []
    density_t: list[np.ndarray] = []
    f_geo_t: list[np.ndarray] = []
    f_sem_t: list[np.ndarray] = []
    aux: list[np.ndarray] = []
    hot_index = {record["dish_id"]: index for index, record in enumerate(records)}

    for batch in loader:
        encoded = teacher.encode(
            batch["rgb"].to(device),
            batch["height"].to(device),
            batch["height01"].to(device),
            batch["name_ids"].to(device),
            batch["priors"].to(device),
            batch["ing_mask"].to(device),
        )
        order.extend(batch["dish_id"])
        mass_t.append(encoded["mass"].detach().cpu().numpy().reshape(-1).astype(np.float32))
        density_t.append(encoded["density"].detach().cpu().numpy().astype(np.float32))
        f_geo_t.append(encoded["f_geo"].detach().cpu().numpy().astype(np.float32))
        f_sem_t.append(encoded["f_sem"].detach().cpu().numpy().astype(np.float32))
        aux.append(
            np.stack(
                [
                    multihot_from_record(records[hot_index[dish]], sp.AUX_CLASSES)
                    for dish in batch["dish_id"]
                ]
            )
        )

    if order != [record["dish_id"] for record in records]:
        raise RuntimeError("teacher target order does not match the training record order")
    payload = {
        "dish_id": np.asarray(order),
        "mass_t": np.concatenate(mass_t),
        "density_t": np.concatenate(density_t),
        "f_geo_t": np.concatenate(f_geo_t),
        "f_sem_t": np.concatenate(f_sem_t),
        "ing_multihot": np.concatenate(aux),
        "teacher_checkpoint_sha256": np.asarray(sha256_file(sp.TEACHER_CHECKPOINT)),
        "teacher_params": np.asarray(count_parameters(teacher)),
        "n": np.asarray(len(order)),
        "eval_mode": np.asarray(True),
        "augmentation": np.asarray(False),
        "ema_weights": np.asarray(True),
    }
    np.savez_compressed(path, **payload)
    summary = {
        "path": str(path),
        "n": len(order),
        "teacher_checkpoint_sha256": str(payload["teacher_checkpoint_sha256"]),
        "teacher_params": int(payload["teacher_params"]),
        "aux_classes": int(payload["ing_multihot"].shape[1]),
        "f_geo_dim": int(payload["f_geo_t"].shape[1]),
        "f_sem_dim": int(payload["f_sem_t"].shape[1]),
        "eval_mode": True,
        "augmentation": False,
        "ema_weights": True,
    }
    Path(sp.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    (Path(sp.OUTPUT_DIR) / "teacher_targets.json").write_text(json.dumps(summary, indent=2) + "\n")
    del teacher
    torch.cuda.empty_cache()
    return summary


def load_teacher_targets() -> dict[str, np.ndarray]:
    path = Path(sp.TEACHER_TARGETS)
    if not path.exists():
        raise RuntimeError("teacher targets are missing; write them before training")
    with np.load(path) as found:
        return {key: found[key] for key in found.files}
