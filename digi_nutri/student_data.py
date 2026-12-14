"""RGB-only student batches with the pre-computed teacher targets.

The student never touches the depth cache: this dataset reads `rgb.npy` only
and never opens a height file. Ingredient tokens appear solely as the
train-time aux multi-hot label for B2b and B3; they are not a model input.

Mixup uses the frozen alpha 0.2 and one lambda per plate. The same lambda
mixes RGB, the plate labels, every continuous teacher target, and the aux
multi-hot (which stays a valid soft BCE target). Discrete ingredient ids are
never interpolated.

At evaluation time `targets` is None, so no teacher target is read at all.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from digi_nutri.data import rgb_uint8_to_model, sample_geometry
from digi_nutri import student_protocol as sp


TARGET_DIMS = {
    "mass_t": (),
    "density_t": (4,),
    "f_geo_t": (sp.TRUNK_CHANNELS,),
    "f_sem_t": (sp.TRUNK_CHANNELS,),
    "ing_multihot": (sp.AUX_CLASSES,),
}


def _rgb_path(cache_dir: str | Path, dish_id: str) -> Path:
    return Path(cache_dir) / f"{dish_id}.rgb.npy"


def load_rgb(cache_dir: str | Path, dish_id: str) -> np.ndarray:
    path = _rgb_path(cache_dir, dish_id)
    if not path.exists():
        raise RuntimeError(f"missing RGB cache for {dish_id} at {path}")
    array = np.load(path)
    if array.shape != (sp.IMAGE_SIZE, sp.IMAGE_SIZE, 3):
        raise RuntimeError(f"{dish_id} RGB cache shape is {array.shape}")
    return array


def assert_rgb_cache_ready(dish_ids: list[str], cache_dir: str | Path) -> None:
    missing = [dish for dish in dish_ids if not _rgb_path(cache_dir, dish).exists()]
    if missing:
        raise RuntimeError(f"RGB cache is missing {missing[:8]}")


class StudentDataset(torch.utils.data.Dataset):
    """RGB plus labels plus, when training, the cached teacher row.

    `targets=None` is the evaluation form: only RGB and the plate labels are
    read. That is what the test-time student actually gets.
    """

    def __init__(
        self,
        records: list[dict],
        targets: dict[str, np.ndarray] | None,
        train: bool,
        cache_dir: str | Path,
    ):
        if train and targets is None:
            raise RuntimeError("student training needs the cached teacher targets")
        self.records = records
        self.train = train
        self.targets = targets
        self.cache_dir = Path(cache_dir)
        if targets is None:
            self.index = None
        else:
            order = {str(dish): index for index, dish in enumerate(targets["dish_id"])}
            missing = [record["dish_id"] for record in records if record["dish_id"] not in order]
            if missing:
                raise RuntimeError(f"teacher targets are missing {missing[:4]}")
            self.index = np.asarray([order[record["dish_id"]] for record in records], dtype=np.int64)
        assert_rgb_cache_ready([record["dish_id"] for record in records], self.cache_dir)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        rot_k, flip_h, flip_v = sample_geometry(self.train)
        rgb = load_rgb(self.cache_dir, record["dish_id"])
        item = {
            "dish_id": record["dish_id"],
            "group_id": record["group_id"],
            "rgb": rgb_uint8_to_model(rgb, rot_k, flip_h, flip_v, jitter=self.train),
            "nutrition": torch.tensor(record["nutrition"], dtype=torch.float32),
            "mass": torch.tensor(record["mass"], dtype=torch.float32),
        }
        if self.targets is not None:
            row = int(self.index[index])
            for name, shape in TARGET_DIMS.items():
                value = np.asarray(self.targets[name][row], dtype=np.float32).reshape(shape)
                item[name] = torch.from_numpy(value)
        return item


def collate_student(batch: list[dict]) -> dict:
    packed = {
        "dish_id": [item["dish_id"] for item in batch],
        "group_id": [item["group_id"] for item in batch],
        "rgb": torch.stack([item["rgb"] for item in batch]),
        "nutrition": torch.stack([item["nutrition"] for item in batch]),
        "mass": torch.stack([item["mass"] for item in batch]),
    }
    for name in TARGET_DIMS:
        if name in batch[0]:
            if not all(name in item for item in batch):
                raise RuntimeError(f"a batch mixed {name} and no {name}")
            packed[name] = torch.stack([item[name] for item in batch])
    return packed


def _mix(tensor: torch.Tensor, permutation: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    weight = lam.view(-1, *([1] * (tensor.ndim - 1))).to(dtype=tensor.dtype)
    return weight * tensor + (1.0 - weight) * tensor.index_select(0, permutation)


def mix_student_batch(batch: dict, alpha: float = sp.MIXUP_ALPHA) -> dict:
    """One lambda per plate across RGB, labels, aux multi-hot, and targets."""
    if alpha <= 0:
        raise ValueError("mixup alpha is frozen above zero")
    batch_size = batch["rgb"].shape[0]
    permutation = torch.randperm(batch_size)
    lam = torch.distributions.Beta(alpha, alpha).sample((batch_size,))
    mixed = {
        "dish_id": batch["dish_id"],
        "group_id": batch["group_id"],
        "rgb": _mix(batch["rgb"], permutation, lam),
        "nutrition": _mix(batch["nutrition"], permutation, lam),
        "mass": _mix(batch["mass"], permutation, lam),
    }
    for name in TARGET_DIMS:
        if name not in batch:
            raise RuntimeError(f"student training batch is missing {name}")
        mixed[name] = _mix(batch[name], permutation, lam)
    return mixed


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_student_loader(
    dataset: StudentDataset,
    batch_size: int,
    train: bool,
    seed: int,
) -> torch.utils.data.DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=4 if train else 2,
        pin_memory=True,
        collate_fn=collate_student,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=False,
    )


ALLOWED_KEYS = frozenset(
    {
        "dish_id",
        "group_id",
        "rgb",
        "nutrition",
        "mass",
        "mass_t",
        "density_t",
        "f_geo_t",
        "f_sem_t",
        "ing_multihot",
    }
)


def assert_no_forbidden_inputs(batch: dict) -> None:
    """The student forward pass may consume RGB only; everything else is a label."""
    extra = set(batch) - ALLOWED_KEYS
    if extra:
        raise RuntimeError(f"student batch carries forbidden tensors: {sorted(extra)}")
