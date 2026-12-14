"""Frozen distillation objective plus L_task.

    L_M     = lambda_M     * SmoothL1(M_hat_S / sigma_M, M_hat_T / sigma_M)
    L_geo   = lambda_geo   * (1 - cos(F_geo_S, F_geo_T))
    L_rho   = lambda_rho   * SmoothL1(rho_hat_S, rho_hat_T)
    L_sem   = lambda_sem   * (1 - cos(F_sem_S, F_sem_T))
    L_aux   = lambda_aux   * BCE(aux_logits, soft multi-hot targets)

Which terms enter depends on the kind:

    b0    L_task only
    b2a   L_M + L_geo
    b2b   L_rho + L_sem + L_aux
    b3    all five

Targets are detached teacher outputs on the same plate, so mass is compared in
grams and density in per-gram units. The teacher is never trained here. The aux
head exists only to shape the student trunk and is dropped at test time.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from digi_nutri import student_protocol as sp
from digi_nutri.loss import TaskLoss


TERMS = {
    sp.B0: (),
    sp.B2A: ("mass", "geo"),
    sp.B2B: ("density", "sem", "aux"),
    sp.B3: ("mass", "geo", "density", "sem", "aux"),
}


def uses(kind: str, term: str) -> bool:
    if kind not in TERMS:
        raise RuntimeError(f"unknown student kind {kind}")
    return term in TERMS[kind]


def _smooth_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred, target, beta=sp.SMOOTH_L1_BETA, reduction="mean")


def _cosine_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = F.normalize(pred, dim=-1, eps=1e-6)
    target = F.normalize(target.detach(), dim=-1, eps=1e-6)
    return (1.0 - (pred * target).sum(dim=-1)).mean()


class StudentLoss(torch.nn.Module):
    """L_task plus the frozen distillation block.

    The mass distillation term is divided by the frozen train-set mean mass
    sigma_M before the SmoothL1, so it lands on the same scale as the mass term
    inside L_task. Without that division a gram-scale target (hundreds of
    grams) would swamp the whole objective. The density term stays in per-gram
    units, which is the same scale the density term of L_task uses. Both choices
    are frozen before training and are not a function of the holdout.
    """

    def __init__(self, sigma_mean: list[float], sigma_mass: float):
        super().__init__()
        self.task = TaskLoss(list(sigma_mean), float(sigma_mass))
        if float(sigma_mass) <= 0:
            raise RuntimeError("the mass scale must be the positive train-set mean mass")
        self.register_buffer("mass_scale", torch.tensor(float(sigma_mass), dtype=torch.float32))
        if sp.LAMBDA_AUX <= 0.0:
            raise RuntimeError("the aux coefficient is frozen above zero")
        if sp.LAMBDA_MASS <= 0.0 or sp.LAMBDA_GEO <= 0.0:
            raise RuntimeError("the mass and geometry coefficients are frozen above zero")
        if sp.LAMBDA_DENSITY <= 0.0 or sp.LAMBDA_SEM <= 0.0:
            raise RuntimeError("the density and semantics coefficients are frozen above zero")

    def forward(
        self,
        kind: str,
        output: dict,
        target: dict,
        mass_gt: torch.Tensor,
        nutrition_gt: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Frozen task loss plus the frozen 0.1 residual-Atwater penalty, then the
        distillation block for this kind.

        The task and residual-Atwater terms apply to all four students, because
        every student carries the same residual head. The only difference between
        the four kinds is the distillation block.
        """
        if kind not in TERMS:
            raise RuntimeError(f"unknown student kind {kind}")
        total = self.task(
            output["mass"],
            output["density"],
            mass_gt,
            nutrition_gt,
            delta_cal=output["delta_cal"],
        )
        parts = {"task": float(total.detach())}
        if kind == sp.B0:
            return total, parts

        if uses(kind, "mass"):
            term = sp.LAMBDA_MASS * _smooth_l1(
                output["mass"].reshape(-1) / self.mass_scale,
                target["mass_t"].detach().reshape(-1) / self.mass_scale,
            )
            total = total + term
            parts["mass"] = float(term.detach())
        if uses(kind, "geo"):
            term = sp.LAMBDA_GEO * _cosine_distance(output["f_geo"], target["f_geo_t"])
            total = total + term
            parts["geo"] = float(term.detach())
        if uses(kind, "density"):
            term = sp.LAMBDA_DENSITY * _smooth_l1(output["density"], target["density_t"].detach())
            total = total + term
            parts["density"] = float(term.detach())
        if uses(kind, "sem"):
            term = sp.LAMBDA_SEM * _cosine_distance(output["f_sem"], target["f_sem_t"])
            total = total + term
            parts["sem"] = float(term.detach())
        if uses(kind, "aux"):
            if "aux_logits" not in output or "ing_multihot" not in target:
                raise RuntimeError(f"{kind} needs the aux head and multi-hot targets")
            logits = output["aux_logits"]
            labels = target["ing_multihot"].detach().to(dtype=logits.dtype)
            if logits.shape != labels.shape:
                raise RuntimeError(
                    f"aux logits {tuple(logits.shape)} do not match labels {tuple(labels.shape)}"
                )
            if float(labels.min()) < 0.0 or float(labels.max()) > 1.0:
                raise RuntimeError("soft multi-hot targets left [0, 1]")
            term = sp.LAMBDA_AUX * F.binary_cross_entropy_with_logits(logits, labels)
            total = total + term
            parts["aux"] = float(term.detach())
        return total, parts
