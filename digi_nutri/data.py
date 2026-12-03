"""RGB batches, shared geometric augmentation, height cache, and ingredient tokens."""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ColorJitter

from digi_nutri.ingredients import encode_ingredients
from digi_nutri.metadata import nutrition_vector
from digi_nutri.depth_to_height import depth_raw_to_height01
from digi_nutri.protocol import (
    COLOR_JITTER,
    HFLIP_P,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_INGREDIENTS,
    VFLIP_P,
)

_RGB_JITTER = ColorJitter(
    brightness=COLOR_JITTER[0],
    contrast=COLOR_JITTER[1],
    saturation=COLOR_JITTER[2],
    hue=COLOR_JITTER[3],
)
from digi_nutri.usda import USDADictionary


def sample_geometry(train: bool, rng: random.Random | None = None) -> tuple[int, bool, bool]:
    """Train-only dihedral draw. Evaluation returns the identity."""
    if not train:
        return 0, False, False
    draw = random if rng is None else rng
    rot_k = draw.randrange(4)
    flip_h = draw.random() < HFLIP_P
    flip_v = draw.random() < VFLIP_P
    return rot_k, flip_h, flip_v


def apply_geometry(array: np.ndarray, rot_k: int, flip_h: bool, flip_v: bool) -> np.ndarray:
    """Rotate by rot_k * 90 degrees, then flip. Labels are not an input."""
    if rot_k not in (0, 1, 2, 3):
        raise ValueError(f"rotation k must be 0..3, got {rot_k}")
    out = np.rot90(np.asarray(array), k=rot_k, axes=(0, 1))
    if flip_h:
        out = np.flip(out, axis=1)
    if flip_v:
        out = np.flip(out, axis=0)
    return np.ascontiguousarray(out)


def make_records(
    dish_ids: list[str],
    dishes: dict[str, dict],
    groups: dict[str, str],
    usda: USDADictionary,
    vocab: dict,
) -> list[dict]:
    if usda is None or vocab is None:
        raise ValueError("t_multi requires the static USDA dictionary and vocabulary")
    records = []
    for dish_id in dish_ids:
        dish = dishes[dish_id]
        name_ids, priors, mask = encode_ingredients(dish, usda, vocab, MAX_INGREDIENTS)
        records.append(
            {
                "dish_id": dish_id,
                "group_id": groups[dish_id],
                "nutrition": nutrition_vector(dish),
                "mass": float(dish["mass"]),
                "name_ids": name_ids,
                "priors": priors,
                "ing_mask": mask,
            }
        )
    return records


def _imagenet(array_hwc: np.ndarray) -> torch.Tensor:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    normalized = (array_hwc.astype(np.float32) - mean) / std
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))


def color_jitter_rgb(array_hwc: np.ndarray) -> np.ndarray:
    """Light color jitter. Height maps must not be passed here."""
    if array_hwc.ndim != 3 or array_hwc.shape[2] != 3:
        raise ValueError("color jitter takes an RGB HWC array")
    image = Image.fromarray(np.asarray(array_hwc, dtype=np.uint8), mode="RGB")
    return np.asarray(_RGB_JITTER(image), dtype=np.uint8)


def rgb_uint8_to_model(
    array_hwc: np.ndarray,
    rot_k: int,
    flip_h: bool,
    flip_v: bool,
    jitter: bool = False,
) -> torch.Tensor:
    array = apply_geometry(array_hwc, rot_k, flip_h, flip_v)
    if jitter:
        array = color_jitter_rgb(array)
    return _imagenet(array.astype(np.float32) / 255.0)


def height01_to_model(
    height_hw: np.ndarray, rot_k: int, flip_h: bool, flip_v: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    height = apply_geometry(np.asarray(height_hw, dtype=np.float32), rot_k, flip_h, flip_v)
    if float(height.min()) < -1e-4 or float(height.max()) > 1.0 + 1e-3:
        raise RuntimeError("height map left the fixed [0, 1] scale")
    stacked = np.repeat(height[:, :, None], 3, axis=2)
    height01 = torch.from_numpy(height[None, ...].astype(np.float32))
    return _imagenet(stacked), height01


def cache_paths(cache_dir: str | Path, dish_id: str) -> tuple[Path, Path]:
    root = Path(cache_dir)
    return root / f"{dish_id}.rgb.npy", root / f"{dish_id}.height.npy"


def read_rgb_uint8(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def read_height01(path: Path, exclude_zeros: bool) -> np.ndarray:
    raw = np.asarray(Image.open(path))
    if raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError(f"{path} is not a 16-bit depth map")
    height = depth_raw_to_height01(raw, exclude_zeros=exclude_zeros)
    resized = cv2.resize(height, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.asarray(resized, dtype=np.float32)


def ensure_cache(
    dish_ids: list[str],
    rgb_root: str | Path,
    depth_root: str | Path,
    cache_dir: str | Path,
    exclude_zeros: bool = True,
) -> None:
    """Build the 384 cache with the frozen height formula. Existing files stay."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "height_formula.json"
    payload = {
        "exclude_border_zeros": bool(exclude_zeros),
        "image_size": IMAGE_SIZE,
        "rgb_resize": "bilinear",
        "height_resize": "linear_after_formula",
    }
    if marker.exists():
        found = json.loads(marker.read_text())
        if found.get("exclude_border_zeros") is not True:
            raise RuntimeError("height cache was built with a different D_table rule")
    else:
        marker.write_text(json.dumps(payload) + "\n")
    rgb_root = Path(rgb_root)
    depth_root = Path(depth_root)
    for index, dish_id in enumerate(dish_ids, start=1):
        rgb_out, height_out = cache_paths(root, dish_id)
        if rgb_out.exists() and height_out.exists():
            continue
        rgb = read_rgb_uint8(rgb_root / dish_id / "rgb.png")
        height = read_height01(depth_root / dish_id / "depth_raw.png", exclude_zeros)
        np.save(rgb_out, rgb)
        np.save(height_out, height.astype(np.float16))
        if index % 250 == 0 or index == len(dish_ids):
            print(f"cache {index}/{len(dish_ids)}", flush=True)


def assert_cache_ready(dish_ids: list[str], cache_dir: str | Path) -> None:
    """Read the existing height cache. Do not rewrite it."""
    root = Path(cache_dir)
    marker = root / "height_formula.json"
    if not marker.exists():
        raise RuntimeError("height cache has no formula marker")
    found = json.loads(marker.read_text())
    if found.get("exclude_border_zeros") is not True:
        raise RuntimeError("height cache was not built with missing-depth zeros excluded")
    missing = []
    for dish_id in dish_ids:
        rgb_path, height_path = cache_paths(root, dish_id)
        if not rgb_path.exists() or not height_path.exists():
            missing.append(dish_id)
        if len(missing) > 8:
            break
    if missing:
        raise RuntimeError(f"height cache is missing files: {missing}")


def _load_rgb(cache_dir: Path, dish_id: str) -> np.ndarray:
    path, _height = cache_paths(cache_dir, dish_id)
    array = np.load(path)
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise RuntimeError(f"{dish_id} rgb cache shape is {array.shape}")
    return array


def _load_height(cache_dir: Path, dish_id: str) -> np.ndarray:
    _rgb, path = cache_paths(cache_dir, dish_id)
    array = np.load(path).astype(np.float32)
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"{dish_id} height cache shape is {array.shape}")
    return array


class PlateDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        records: list[dict],
        train: bool,
        cache_dir: str | Path,
        load_height: bool = True,
    ):
        self.records = records
        self.train = train
        self.cache_dir = Path(cache_dir)
        self.load_height = load_height
        assert_cache_ready([record["dish_id"] for record in records], self.cache_dir)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        rot_k, flip_h, flip_v = sample_geometry(self.train)
        rgb = _load_rgb(self.cache_dir, record["dish_id"])
        item = {
            "dish_id": record["dish_id"],
            "group_id": record["group_id"],
            "rgb": rgb_uint8_to_model(rgb, rot_k, flip_h, flip_v, jitter=self.train),
            "nutrition": torch.tensor(record["nutrition"], dtype=torch.float32),
            "mass": torch.tensor(record["mass"], dtype=torch.float32),
            "name_ids": torch.tensor(record["name_ids"], dtype=torch.long),
            "priors": torch.tensor(record["priors"], dtype=torch.float32),
            "ing_mask": torch.tensor(record["ing_mask"], dtype=torch.bool),
        }
        if self.load_height:
            height_hw = _load_height(self.cache_dir, record["dish_id"])
            height, height01 = height01_to_model(height_hw, rot_k, flip_h, flip_v)
            item["height"] = height
            item["height01"] = height01
        return item


def collate_plates(batch: list[dict]) -> dict:
    packed = {
        "dish_id": [item["dish_id"] for item in batch],
        "group_id": [item["group_id"] for item in batch],
        "rgb": torch.stack([item["rgb"] for item in batch]),
        "nutrition": torch.stack([item["nutrition"] for item in batch]),
        "mass": torch.stack([item["mass"] for item in batch]),
        "name_ids": torch.stack([item["name_ids"] for item in batch]),
        "priors": torch.stack([item["priors"] for item in batch]),
        "ing_mask": torch.stack([item["ing_mask"] for item in batch]),
    }
    if "height" in batch[0]:
        packed["height"] = torch.stack([item["height"] for item in batch])
        packed["height01"] = torch.stack([item["height01"] for item in batch])
    return packed


def assert_model_name(kind: str) -> None:
    if kind not in ("b1", "t_multi"):
        raise ValueError("this step trains only b1 and t_multi")
