"""Train one student at a time, resume-safe, then predict with augmentation off.

Four kinds share one architecture and one recipe:

    b0   L_task only. This is the pure-RGB baseline Q1 is asked against.
    b2a  L_task + mass + geometry distillation.
    b2b  L_task + density + semantics distillation + train-time aux head.
    b3   L_task + both paths.

Only RGB reaches the model. Teacher targets are read from the cache that
`teacher_cache.py` wrote once, so the teacher is never re-run inside an epoch.
Checkpoints are per kind, resume at the last finished epoch, and stamp the
frozen student digest so an edited config cannot silently reuse them.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from digi_nutri.engine import assert_gpu0_not_grown
from digi_nutri.metrics import summarize
from digi_nutri.student_data import (
    StudentDataset,
    assert_no_forbidden_inputs,
    make_student_loader,
    mix_student_batch,
)
from digi_nutri.student_loss import StudentLoss
from digi_nutri.student_models import build_student, student_parameter_groups
from digi_nutri import student_protocol as sp


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def frozen_digest(payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checkpoint_path(kind: str) -> Path:
    if kind not in sp.KINDS:
        raise RuntimeError(f"unknown student kind {kind}")
    return Path(sp.CHECKPOINT_DIR) / f"{kind}.pt"


def _clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


@torch.no_grad()
def _update_ema(shadow: dict, model: torch.nn.Module, decay: float) -> None:
    for name, value in model.state_dict().items():
        slot = shadow[name]
        if torch.is_floating_point(value):
            slot.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
        else:
            slot.copy_(value)


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _check_output(kind: str, output: dict, training: bool) -> None:
    """Shape and identity checks. The aux head is a train-time-only branch."""
    mass = output["mass"]
    density = output["density"]
    if mass.ndim != 2 or density.shape != (mass.shape[0], 4):
        raise RuntimeError("student mass and density shapes left the product")
    if not torch.allclose(output["yhat"], mass * density, rtol=1e-4, atol=1e-4):
        raise RuntimeError("student yhat is not predicted mass times predicted density")
    macros = density[:, 1:]
    expected = (
        sp.ATWATER_FAT * macros[:, 0]
        + sp.ATWATER_CARB * macros[:, 1]
        + sp.ATWATER_PRO * macros[:, 2]
        + output["delta_cal"].reshape(-1)
    )
    if not torch.allclose(density[:, 0], expected, rtol=1e-4, atol=1e-4):
        raise RuntimeError("student energy density left the residual Atwater formula")
    if mass.shape[1] != 1:
        raise RuntimeError("student mass must be one column")
    carries_head = kind in (sp.B2B, sp.B3)
    if carries_head and not training and "aux_logits" in output:
        raise RuntimeError(f"{kind} must drop the aux head at test time")
    wants_aux = carries_head and training
    if wants_aux != ("aux_logits" in output):
        raise RuntimeError(f"{kind} aux head presence is wrong for training={training}")


def build_for(kind: str, config: dict, pretrained: bool):
    if kind not in sp.KINDS:
        raise RuntimeError(f"unknown student kind {kind}")
    return build_student(
        kind,
        float(config["init_mass"]),
        list(config["init_density"]),
        pretrained,
        sp.AUX_CLASSES,
    )


def train_student(
    kind: str,
    frozen: dict,
    records: list[dict],
    targets: dict[str, np.ndarray],
    device: torch.device,
    gpu0_baseline: int,
    smoke_steps: int = 0,
) -> Path | None:
    config = frozen["teacher"]
    digest = frozen["digest"]
    assert_gpu0_not_grown(gpu0_baseline)
    set_seed(int(sp.SEED))
    torch.backends.cudnn.benchmark = True
    dataset = StudentDataset(records, targets, train=True, cache_dir=config["cache_dir"])
    loader = make_student_loader(dataset, sp.BATCH_SIZE, train=True, seed=sp.SEED)
    path = checkpoint_path(kind)
    loss_fn = StudentLoss(config["sigma_mean"], float(config["sigma_mass"]))
    start = 0
    resumed = False
    ema_state = None

    if smoke_steps > 0:
        model = build_for(kind, config, pretrained=True)
    elif path.exists():
        model = build_for(kind, config, pretrained=False)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("kind") != kind or saved.get("frozen_digest") != digest:
            raise RuntimeError(f"{kind} checkpoint does not match the frozen student config")
        if float(saved.get("ema_decay", -1)) != sp.EMA_DECAY:
            raise RuntimeError(f"{kind} checkpoint has a different EMA decay")
        model.load_state_dict(saved["model"])
        start = int(saved["epoch"])
        resumed = True
        ema_state = saved["ema"]
        print(f"{kind} resume at epoch {start}", flush=True)
        del saved
    else:
        model = build_for(kind, config, pretrained=True)

    model = model.to(device)
    ema = _clone_state(model) if ema_state is None else {k: v.to(device) for k, v in ema_state.items()}
    loss_fn = loss_fn.to(device)
    optimizer = torch.optim.AdamW(
        student_parameter_groups(model), weight_decay=sp.WEIGHT_DECAY, betas=sp.ADAM_BETAS
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=sp.EPOCHS, eta_min=sp.ETA_MIN
    )
    if resumed:
        saved = torch.load(path, map_location=device, weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        del saved
    if smoke_steps <= 0 and start >= sp.EPOCHS:
        print(f"{kind} already finished {start} epochs", flush=True)
        return path

    steps_left = smoke_steps if smoke_steps > 0 else None
    epoch_end = 1 if smoke_steps > 0 else sp.EPOCHS
    for epoch in range(start, epoch_end):
        model.train()
        total = 0.0
        seen = 0
        parts_total: dict[str, float] = {}
        checked = False
        for batch in loader:
            assert_no_forbidden_inputs(batch)
            optimizer.zero_grad(set_to_none=True)
            batch = mix_student_batch(batch)
            rgb = batch["rgb"].to(device, non_blocking=True)
            output = model(rgb)
            if not checked:
                _check_output(kind, output, training=True)
                checked = True
            target = {
                "mass_t": batch["mass_t"].to(device, non_blocking=True),
                "density_t": batch["density_t"].to(device, non_blocking=True),
                "f_geo_t": batch["f_geo_t"].to(device, non_blocking=True),
                "f_sem_t": batch["f_sem_t"].to(device, non_blocking=True),
                "ing_multihot": batch["ing_multihot"].to(device, non_blocking=True),
            }
            loss, parts = loss_fn(
                kind,
                output,
                target,
                batch["mass"].to(device, non_blocking=True),
                batch["nutrition"].to(device, non_blocking=True),
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"{kind} non-finite loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            _update_ema(ema, model, sp.EMA_DECAY)
            total += float(loss.item()) * rgb.shape[0]
            seen += rgb.shape[0]
            for name, value in parts.items():
                parts_total[name] = parts_total.get(name, 0.0) + value * rgb.shape[0]
            if steps_left is not None:
                steps_left -= 1
                if steps_left <= 0:
                    print(f"{kind} smoke steps done loss {total / max(seen, 1):.6f}", flush=True)
                    return None
        scheduler.step()
        assert_gpu0_not_grown(gpu0_baseline)
        if smoke_steps > 0:
            continue
        payload = {
            "epoch": epoch + 1,
            "kind": kind,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "frozen_digest": digest,
            "ema": {name: value.detach().cpu() for name, value in ema.items()},
            "ema_decay": sp.EMA_DECAY,
        }
        _save(path, payload)
        lrs = [group["lr"] for group in optimizer.param_groups]
        breakdown = " ".join(
            f"{name} {value / max(seen, 1):.4f}" for name, value in sorted(parts_total.items())
        )
        print(
            f"{kind} epoch {epoch + 1}/{sp.EPOCHS} loss {total / max(seen, 1):.6f} "
            f"lr_trunk {lrs[0]:.8f} lr_head {lrs[1]:.8f} {breakdown}",
            flush=True,
        )
    return path


@torch.no_grad()
def predict_student(
    kind: str,
    frozen: dict,
    records: list[dict],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Test-time path: RGB only. No depth, no teacher, no aux head."""
    config = frozen["teacher"]
    path = checkpoint_path(kind)
    if not path.exists():
        raise RuntimeError(f"missing {kind} checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("kind") != kind:
        raise RuntimeError(f"checkpoint {path} is not {kind}")
    if int(saved["epoch"]) != sp.EPOCHS:
        raise RuntimeError(f"{kind} checkpoint is at epoch {saved['epoch']}, not {sp.EPOCHS}")
    if saved.get("frozen_digest") != frozen["digest"]:
        raise RuntimeError(f"{kind} checkpoint does not match the frozen student config")
    if float(saved.get("ema_decay", -1)) != sp.EMA_DECAY:
        raise RuntimeError("prediction requires the frozen EMA weights")
    model = build_for(kind, config, pretrained=False)
    model.load_state_dict(saved["ema"])
    model.eval()
    model = model.to(device)
    del saved
    dataset = StudentDataset(records, None, train=False, cache_dir=config["cache_dir"])
    loader = make_student_loader(dataset, sp.BATCH_SIZE, train=False, seed=sp.SEED)
    dish_ids: list[str] = []
    groups: list[str] = []
    yhat: list[np.ndarray] = []
    mass_hat: list[np.ndarray] = []
    density_hat: list[np.ndarray] = []
    nutrition: list[np.ndarray] = []
    mass: list[np.ndarray] = []
    delta: list[np.ndarray] = []
    for batch in loader:
        assert_no_forbidden_inputs(batch)
        output = model(batch["rgb"].to(device, non_blocking=True))
        _check_output(kind, output, training=False)
        dish_ids.extend(batch["dish_id"])
        groups.extend(batch["group_id"])
        yhat.append(output["yhat"].detach().cpu().numpy())
        mass_hat.append(output["mass"].detach().cpu().numpy().reshape(-1))
        density_hat.append(output["density"].detach().cpu().numpy())
        nutrition.append(batch["nutrition"].numpy())
        mass.append(batch["mass"].numpy().reshape(-1))
        delta.append(output["delta_cal"].detach().cpu().numpy().reshape(-1))
    packed = {
        "dish_id": np.asarray(dish_ids),
        "group_id": np.asarray(groups),
        "yhat": np.concatenate(yhat, axis=0),
        "mass_hat": np.concatenate(mass_hat),
        "density_hat": np.concatenate(density_hat, axis=0),
        "nutrition": np.concatenate(nutrition, axis=0),
        "mass": np.concatenate(mass),
        "delta_cal": np.concatenate(delta),
    }
    if not np.allclose(
        packed["yhat"], packed["mass_hat"][:, None] * packed["density_hat"], rtol=1e-4, atol=1e-4
    ):
        raise RuntimeError("student prediction is not predicted mass times predicted density")
    return packed


def align(rows: dict, dish_ids: list[str], groups: dict[str, str]) -> dict:
    order = {dish_id: index for index, dish_id in enumerate(rows["dish_id"].tolist())}
    if set(order) != set(dish_ids):
        raise RuntimeError("student predictions do not cover the requested plates")
    index = [order[dish_id] for dish_id in dish_ids]
    aligned = {key: value[index] for key, value in rows.items()}
    aligned["group_id"] = np.asarray([groups[dish_id] for dish_id in dish_ids])
    if rows["group_id"][index].tolist() != aligned["group_id"].tolist():
        raise RuntimeError("student group ids drifted from the frozen plate map")
    return aligned


def summarize_rows(rows: dict) -> dict:
    summary = summarize(rows["yhat"], rows["nutrition"])
    summary["mass"] = summarize(
        rows["mass_hat"].reshape(-1, 1), rows["mass"].reshape(-1, 1), columns=("mass",)
    )["mass"]
    return summary
