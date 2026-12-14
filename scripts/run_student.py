"""Freeze the student step, cache teacher targets, train four students, read once.

Run on physical GPU 1. GPU 0 keeps the local Qwen process untouched. Safe to
re-enter after a crash: finished epochs resume from the per-kind checkpoint, and
the official holdout is refused if it was already read.

Steps, in order:
  1. write results/student/frozen_config.json (recipe, coefficients, counts)
  2. cache this round's teacher targets on the 2754 training plates
  3. train b0, b2a, b2b, b3 - one 60-epoch run each
  4. train metrics for all four
  5. one official 507-plate read, then Q1 and Q2
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch

from digi_nutri.engine import (
    assert_gpu0_not_grown,
    assert_gpu1_idle,
    require_physical_gpu1,
)
from digi_nutri.evaluate import cohort, records_for
from digi_nutri.metadata import load_dish_table
from digi_nutri.reshoot import plate_groups
from digi_nutri.student_engine import frozen_digest, set_seed, train_student
from digi_nutri.student_evaluate import evaluate_holdout, evaluate_train
from digi_nutri.student_prepare import build_frozen_config, load_frozen_config
from digi_nutri.student_report import write_report
from digi_nutri.teacher_cache import load_teacher_targets, write_teacher_targets
from digi_nutri import student_protocol as sp


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _lock(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        pid = int(path.read_text().strip())
        if _pid_alive(pid) and pid != os.getpid():
            raise SystemExit(f"student step already running as pid {pid}")
    path.write_text(str(os.getpid()))


def _unlock(path: Path) -> None:
    if path.exists() and path.read_text().strip() == str(os.getpid()):
        path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="all", help="all, targets, or a kind like b3")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--refreeze", action="store_true")
    args = parser.parse_args()

    if (ROOT / sp.HOLDOUT_METRICS).exists():
        raise SystemExit("holdout metrics already exist; refusing another official read")
    device = require_physical_gpu1()
    memory = assert_gpu1_idle()
    print(f"gpu memory MiB before training: {memory}", flush=True)

    lock = ROOT / "outputs" / "student.pid"
    _lock(lock)
    try:
        frozen_path = ROOT / sp.FROZEN_PATH
        if args.refreeze or not frozen_path.exists():
            print("freezing the student config", flush=True)
            build_frozen_config(ROOT)
        frozen = load_frozen_config(ROOT)
        frozen["digest"] = frozen_digest(frozen)
        set_seed(sp.SEED)
        config = frozen["teacher"]

        if args.only == "targets":
            train_ids, _ = cohort(config)
            dishes = load_dish_table(
                Path(sp.META_DIR) / "dish_metadata_cafe1.csv",
                Path(sp.META_DIR) / "dish_metadata_cafe2.csv",
            )
            records = records_for(train_ids, dishes, config, ROOT)
            summary = write_teacher_targets(config, records, device)
            print(f"teacher targets {summary}", flush=True)
            return

        targets = load_teacher_targets()
        train_ids, _test_ids = cohort(config)
        dishes = load_dish_table(
            Path(sp.META_DIR) / "dish_metadata_cafe1.csv",
            Path(sp.META_DIR) / "dish_metadata_cafe2.csv",
        )
        groups = plate_groups(train_ids, dishes)
        records = records_for(train_ids, dishes, config, ROOT)
        if [row["group_id"] for row in records] != [groups[dish_id] for dish_id in train_ids]:
            raise RuntimeError("train group ids drifted")
        if int(targets["mass_t"].shape[0]) != len(records):
            raise RuntimeError("teacher target rows do not cover the training plates")

        kinds = sp.KINDS if args.only == "all" else (args.only,)
        for kind in kinds:
            if kind not in sp.KINDS:
                raise SystemExit(f"unknown kind {kind}")
            print(f"start {kind} on physical GPU 1 ({device})", flush=True)
            train_student(
                kind,
                frozen,
                records,
                targets,
                device,
                gpu0_baseline=memory[0],
                smoke_steps=int(args.smoke_steps),
            )
            assert_gpu0_not_grown(memory[0])
        if int(args.smoke_steps) > 0:
            print("smoke finished without a holdout", flush=True)
            return
        missing = [kind for kind in sp.KINDS if not (ROOT / sp.CHECKPOINT_DIR / f"{kind}.pt").exists()]
        if missing:
            print(f"not all students are trained yet: {missing}", flush=True)
            return
        torch.cuda.empty_cache()
        assert_gpu0_not_grown(memory[0])
        if not (ROOT / sp.TRAIN_METRICS).exists():
            evaluate_train(frozen, device, ROOT)
            write_report(ROOT)
        evaluate_holdout(frozen, device, ROOT)
        write_report(ROOT)
        print(f"student step finished; see {sp.REPORT_PATH}", flush=True)
    finally:
        _unlock(lock)


if __name__ == "__main__":
    main()
