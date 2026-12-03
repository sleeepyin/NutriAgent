"""One lambda mixes RGB, height, mass, nutrition, and ingredient multi-hot weights."""

from __future__ import annotations

import torch

from digi_nutri.protocol import MIXUP_ALPHA


def sample_mixup(batch_size: int, alpha: float = MIXUP_ALPHA) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0:
        raise ValueError("mixup alpha is frozen at 0.2")
    permutation = torch.randperm(batch_size)
    lam = torch.distributions.Beta(alpha, alpha).sample((batch_size,))
    return permutation, lam


def _mix(tensor: torch.Tensor, permutation: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    weight = lam.view(-1, *([1] * (tensor.ndim - 1))).to(dtype=tensor.dtype)
    partner = tensor.index_select(0, permutation)
    return weight * tensor + (1.0 - weight) * partner


def mix_ingredient_tokens(
    name_ids: torch.Tensor,
    priors: torch.Tensor,
    mask: torch.Tensor,
    permutation: torch.Tensor,
    lam: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft multi-hot on the frozen token ids, then a weighted token list.

    A token in both dishes keeps one row. Its weight is lam + (1 - lam).
    The USDA prior is the token's own prior, not an interpolation of names.
    """
    rows: list[dict[int, tuple[float, torch.Tensor]]] = []
    width = 1
    for row in range(name_ids.shape[0]):
        found: dict[int, tuple[float, torch.Tensor]] = {}
        sources = (
            (int(row), float(lam[row])),
            (int(permutation[row]), float(1.0 - lam[row])),
        )
        for source, weight in sources:
            for token_index in range(name_ids.shape[1]):
                if not bool(mask[source, token_index]):
                    continue
                token = int(name_ids[source, token_index])
                if token <= 0:
                    continue
                prior = priors[source, token_index]
                if token in found:
                    old_weight, old_prior = found[token]
                    if not torch.allclose(old_prior, prior):
                        raise RuntimeError(f"token {token} has two USDA priors")
                    found[token] = (old_weight + weight, old_prior)
                else:
                    found[token] = (weight, prior)
        rows.append(found)
        width = max(width, len(found))
    if width > 96:
        raise RuntimeError(f"mixed ingredient list is {width}, above 96")
    batch = name_ids.shape[0]
    mixed_ids = torch.zeros(batch, width, dtype=torch.long)
    mixed_priors = torch.zeros(batch, width, 4, dtype=priors.dtype)
    mixed_weights = torch.zeros(batch, width, dtype=priors.dtype)
    mixed_mask = torch.zeros(batch, width, dtype=torch.bool)
    for row, found in enumerate(rows):
        for column, (token, (weight, prior)) in enumerate(found.items()):
            mixed_ids[row, column] = token
            mixed_priors[row, column] = prior
            mixed_weights[row, column] = weight
            mixed_mask[row, column] = weight > 0
    return mixed_ids, mixed_priors, mixed_weights, mixed_mask


def mix_batch(kind: str, batch: dict, alpha: float = MIXUP_ALPHA) -> dict:
    """Apply one lambda per plate across every continuous input of that plate."""
    permutation, lam = sample_mixup(batch["rgb"].shape[0], alpha)
    mixed = {
        "dish_id": batch["dish_id"],
        "group_id": batch["group_id"],
        "rgb": _mix(batch["rgb"], permutation, lam),
        "nutrition": _mix(batch["nutrition"], permutation, lam),
        "mass": _mix(batch["mass"], permutation, lam),
        "name_ids": batch["name_ids"],
        "priors": batch["priors"],
        "ing_mask": batch["ing_mask"],
    }
    if kind == "b1":
        if "height" in batch:
            raise RuntimeError("B1 mixup received a height tensor")
        return mixed
    if kind != "t_multi":
        raise RuntimeError(f"mixup is only defined for b1 and t_multi, not {kind}")
    mixed["height"] = _mix(batch["height"], permutation, lam)
    mixed["height01"] = _mix(batch["height01"], permutation, lam)
    ids, priors, weights, mask = mix_ingredient_tokens(
        batch["name_ids"], batch["priors"], batch["ing_mask"], permutation, lam
    )
    mixed["name_ids"] = ids
    mixed["priors"] = priors
    mixed["ing_weights"] = weights
    mixed["ing_mask"] = mask
    return mixed
