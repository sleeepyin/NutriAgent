"""Train metrics for all four students, then one official holdout read.

The holdout is read exactly once for this step and covers all four students at
the same time, so no student setting is compared across two different reads.
Q1 and Q2 are computed on that single read.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from digi_nutri.bootstrap import contrast_ci
from digi_nutri.evaluate import cohort, records_for
from digi_nutri.metadata import load_dish_table
from digi_nutri.reshoot import plate_groups
from digi_nutri.student_engine import (
    align,
    checkpoint_path,
    predict_student,
    summarize_rows,
)
from digi_nutri.student_prepare import assert_matches_protocol
from digi_nutri.student_verdict import student_verdict
from digi_nutri.engine import sha256_file
from digi_nutri import student_protocol as sp


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def mae_block(summary: dict) -> dict:
    block = {name: summary[name]["mae"] for name in sp.NUTRIENTS}
    block["mass"] = summary["mass"]["mae"]
    return block


def dataset_pmae_block(summary: dict) -> dict:
    block = {name: summary[name]["dataset_pmae"] for name in sp.NUTRIENTS}
    block["mass"] = summary["mass"]["dataset_pmae"]
    return block


def plate_pmae_block(summary: dict) -> dict:
    block = {name: summary[name]["plate_pmae"] for name in sp.NUTRIENTS}
    block["mass"] = summary["mass"]["plate_pmae"]
    return block


def _labels_match(reference: dict, other: dict, label: str) -> None:
    if not np.allclose(reference["nutrition"], other["nutrition"], rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"{label} does not share nutrition labels")
    if not np.allclose(reference["mass"], other["mass"], rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"{label} does not share mass labels")


def _write_predictions(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = rows[sp.B0]
    header = ["dish_id", "group_id", "mass_gt"]
    header.extend(f"{name}_gt" for name in sp.NUTRIENTS)
    for kind in sp.KINDS:
        header.append(f"{kind}_mass_hat")
        header.extend(f"{kind}_{name}_hat" for name in sp.NUTRIENTS)
        header.append(f"{kind}_delta_cal")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, dish_id in enumerate(reference["dish_id"]):
            line = [dish_id, reference["group_id"][index], f"{float(reference['mass'][index]):.8f}"]
            line.extend(f"{float(reference['nutrition'][index, i]):.8f}" for i in range(4))
            for kind in sp.KINDS:
                block = rows[kind]
                if block["dish_id"][index] != dish_id:
                    raise RuntimeError("student prediction rows are not aligned")
                line.append(f"{float(block['mass_hat'][index]):.8f}")
                line.extend(f"{float(block['yhat'][index, i]):.8f}" for i in range(4))
                line.append(f"{float(block['delta_cal'][index]):.8f}")
            writer.writerow(line)


def _checkpoints_present() -> list[str]:
    return [kind for kind in sp.KINDS if not checkpoint_path(kind).exists()]


def evaluate_train(
    frozen: dict,
    device: torch.device,
    root: Path,
) -> dict:
    if (root / sp.HOLDOUT_METRICS).exists():
        raise SystemExit("holdout metrics already exist; not recomputing train metrics")
    config = frozen["teacher"]
    train_ids, test_ids = cohort(config)
    dishes = load_dish_table(
        Path(sp.META_DIR) / "dish_metadata_cafe1.csv",
        Path(sp.META_DIR) / "dish_metadata_cafe2.csv",
    )
    groups = plate_groups(train_ids, dishes)
    records = records_for(train_ids, dishes, config, root)
    missing = _checkpoints_present()
    if missing:
        raise RuntimeError(f"missing student checkpoints: {missing}")
    rows = {}
    for kind in sp.KINDS:
        raw = predict_student(kind, frozen, records, device)
        rows[kind] = align(raw, train_ids, groups)
        if set(rows[kind]["dish_id"].tolist()) & set(test_ids):
            raise RuntimeError(f"{kind} train evaluation included an official test id")
        if len(rows[kind]["dish_id"]) != int(config["n_train"]):
            raise RuntimeError(f"{kind} train evaluation did not cover the kept training plates")
    for kind in sp.DISTILLED:
        _labels_match(rows[sp.B0], rows[kind], kind)
    summaries = {kind: summarize_rows(rows[kind]) for kind in sp.KINDS}
    _write_predictions(root / sp.PREDICTIONS_TRAIN, rows)
    payload = {
        "split": "official_depth_train",
        "n": int(config["n_train"]),
        "eval_mode": True,
        "augmentation": False,
        "role": "train metrics only; not a gate",
        "frozen_digest": frozen["digest"],
        "param_counts": frozen["param_counts"],
        "student_inputs": "single overhead RGB only",
        "metrics": summaries,
        "mae": {kind: mae_block(summaries[kind]) for kind in sp.KINDS},
        "dataset_pmae": {kind: dataset_pmae_block(summaries[kind]) for kind in sp.KINDS},
        "plate_pmae": {kind: plate_pmae_block(summaries[kind]) for kind in sp.KINDS},
        "checkpoints": {
            kind: {
                "path": str(checkpoint_path(kind)),
                "sha256": sha256_file(checkpoint_path(kind)),
            }
            for kind in sp.KINDS
        },
        "holdout_evaluated": False,
    }
    _write_json(root / sp.TRAIN_METRICS, payload)
    print("student train metrics recorded", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def evaluate_holdout(
    frozen: dict,
    device: torch.device,
    root: Path,
) -> dict:
    if (root / sp.HOLDOUT_METRICS).exists():
        raise SystemExit("holdout metrics already exist; refusing another official read")
    if not (root / sp.TRAIN_METRICS).exists():
        raise SystemExit("train metrics are missing; refusing the official read")
    config = frozen["teacher"]
    train_ids, test_ids = cohort(config)
    if len(test_ids) != 507 or len(set(test_ids)) != 507:
        raise RuntimeError("the official holdout is not 507 unique plates")
    if set(train_ids) & set(test_ids):
        raise RuntimeError("train and holdout overlap")
    dishes = load_dish_table(
        Path(sp.META_DIR) / "dish_metadata_cafe1.csv",
        Path(sp.META_DIR) / "dish_metadata_cafe2.csv",
    )
    groups = plate_groups(test_ids, dishes)
    saved_groups = json.loads((root / sp.PLATE_GROUPS_PATH).read_text())
    if saved_groups != groups:
        raise RuntimeError("holdout plate groups do not match the frozen map")
    if len(set(groups.values())) != int(config["n_test_groups"]):
        raise RuntimeError("holdout group count does not match the frozen v4 teacher map")

    records = records_for(test_ids, dishes, config, root)
    rows = {}
    for kind in sp.KINDS:
        raw = predict_student(kind, frozen, records, device)
        rows[kind] = align(raw, test_ids, groups)
        if rows[kind]["dish_id"].tolist() != test_ids:
            raise RuntimeError(f"{kind} holdout rows are not in official test order")
    for kind in sp.DISTILLED:
        _labels_match(rows[sp.B0], rows[kind], kind)

    summaries = {kind: summarize_rows(rows[kind]) for kind in sp.KINDS}
    group_ids = [str(group) for group in rows[sp.B0]["group_id"]]
    joint = rows[sp.B3]
    contrasts: dict[str, dict] = {}
    flat: list[dict] = []
    for comparator in (sp.B0, sp.B2A, sp.B2B):
        block = {}
        other = rows[comparator]
        for nutrient in list(sp.NUTRIENTS) + ["mass"]:
            if nutrient == "mass":
                method_pred, base_pred = joint["mass_hat"], other["mass_hat"]
                target = joint["mass"]
                other_target = other["mass"]
            else:
                index = list(sp.NUTRIENTS).index(nutrient)
                method_pred = joint["yhat"][:, index]
                base_pred = other["yhat"][:, index]
                target = joint["nutrition"][:, index]
                other_target = other["nutrition"][:, index]
            if not np.allclose(target, other_target, rtol=1e-4, atol=1e-4):
                raise RuntimeError(f"{nutrient} labels differ between {sp.B3} and {comparator}")
            block[nutrient] = {
                metric: contrast_ci(method_pred, base_pred, target, group_ids, metric)
                for metric in sp.HEADLINE_METRICS
            }
            if nutrient == "mass":
                continue
            for metric in sp.HEADLINE_METRICS:
                row = block[nutrient][metric]
                flat.append(
                    {
                        "comparator": comparator,
                        "nutrient": nutrient,
                        "metric": metric,
                        "lo": row["lo"],
                        "hi": row["hi"],
                        "below_zero": bool(float(row["hi"]) < 0.0),
                    }
                )
        contrasts[comparator] = block

    mass_intervals = {
        comparator: {
            metric: {
                "lo": contrasts[comparator]["mass"][metric]["lo"],
                "hi": contrasts[comparator]["mass"][metric]["hi"],
                "below_zero": bool(float(contrasts[comparator]["mass"][metric]["hi"]) < 0.0),
            }
            for metric in sp.HEADLINE_METRICS
        }
        for comparator in (sp.B0, sp.B2A, sp.B2B)
    }

    verdict = student_verdict(contrasts)
    _write_predictions(root / sp.PREDICTIONS_HOLDOUT, rows)
    payload = {
        "split": "official_depth_test",
        "n": len(test_ids),
        "n_groups": len(set(groups.values())),
        "train_holdout_overlap": 0,
        "eval_mode": True,
        "augmentation": False,
        "student_inputs": "single overhead RGB only; no depth, no ingredients, no USDA table",
        "teacher_used_at_test_time": False,
        "frozen_digest": frozen["digest"],
        "param_counts": frozen["param_counts"],
        "metrics": summaries,
        "mae": {kind: mae_block(summaries[kind]) for kind in sp.KINDS},
        "dataset_pmae": {kind: dataset_pmae_block(summaries[kind]) for kind in sp.KINDS},
        "plate_pmae": {kind: plate_pmae_block(summaries[kind]) for kind in sp.KINDS},
        "contrasts": contrasts,
        "intervals": flat,
        "mass_intervals": mass_intervals,
        "q1": verdict["q1"],
        "q2": verdict["q2"],
        "overall": verdict["overall"],
        "absolute_gate": "none on the student step",
        "ema_weights": True,
        "holdout_reads": 1,
        "holdout_evaluated_once": True,
        "checkpoints": {
            kind: {
                "path": str(checkpoint_path(kind)),
                "sha256": sha256_file(checkpoint_path(kind)),
            }
            for kind in sp.KINDS
        },
    }
    _write_json(root / sp.HOLDOUT_METRICS, payload)
    print(verdict["q1"]["verdict"], verdict["q2"]["verdict"], flush=True)
    return payload
