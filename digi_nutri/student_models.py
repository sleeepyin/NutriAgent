"""RGB-only student. Two adapters, a product, and a train-time aux head.

The student never reads depth, ingredient names, or a USDA table. It sees one
overhead RGB image. The geometry adapter produces the mass branch feature
F_geo^S, the semantic adapter produces the density branch feature F_sem^S, and
the plate estimate is predicted mass times predicted density:

    yhat = M_hat * rho_hat
    rho_cal = 9*rho_fat + 4*rho_carb + 4*rho_pro + delta_rho_cal

Both adapters are residual MLPs whose last layer starts at zero, so at step 0
the student is the plain pooled trunk. The aux head exists only for B2b and B3
and is dropped at test time.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from digi_nutri.models import (
    ConvNeXtEncoder,
    MLPHead,
    ResidualHead,
    atwater_density,
    count_parameters,
)
from digi_nutri import student_protocol as sp


def _inv_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _check_recipe() -> None:
    """The student recipe must equal the frozen teacher-step recipe."""
    from digi_nutri import protocol as tp

    pairs = (
        ("IMAGE_SIZE", sp.IMAGE_SIZE, tp.IMAGE_SIZE),
        ("EPOCHS", sp.EPOCHS, tp.EPOCHS),
        ("BATCH_SIZE", sp.BATCH_SIZE, tp.BATCH_SIZE),
        ("HEAD_LR", sp.HEAD_LR, tp.HEAD_LR),
        ("BACKBONE_LR", sp.BACKBONE_LR, tp.BACKBONE_LR),
        ("WEIGHT_DECAY", sp.WEIGHT_DECAY, tp.WEIGHT_DECAY),
        ("ADAM_BETAS", sp.ADAM_BETAS, tp.ADAM_BETAS),
        ("ETA_MIN", sp.ETA_MIN, tp.ETA_MIN),
        ("DROPOUT_P", sp.DROPOUT_P, tp.DROPOUT_P),
        ("DROP_PATH_RATE", sp.DROP_PATH_RATE, tp.DROP_PATH_RATE),
        ("MIXUP_ALPHA", sp.MIXUP_ALPHA, tp.MIXUP_ALPHA),
        ("EMA_DECAY", sp.EMA_DECAY, tp.EMA_DECAY),
        ("SEED", sp.SEED, tp.SEED),
        ("RESIDUAL_LOSS_WEIGHT", sp.RESIDUAL_LOSS_WEIGHT, tp.RESIDUAL_LOSS_WEIGHT),
        ("ATWATER_FAT", sp.ATWATER_FAT, tp.ATWATER_FAT),
        ("ATWATER_CARB", sp.ATWATER_CARB, tp.ATWATER_CARB),
        ("ATWATER_PRO", sp.ATWATER_PRO, tp.ATWATER_PRO),
        ("MASS_FLOOR_G", sp.MASS_FLOOR_G, tp.MASS_FLOOR_G),
        ("SMOOTH_L1_BETA", sp.SMOOTH_L1_BETA, tp.SMOOTH_L1_BETA),
        ("LOSS_MASS_WEIGHT", sp.LOSS_MASS_WEIGHT, tp.LOSS_MASS_WEIGHT),
        ("LOSS_DENSITY_WEIGHT", sp.LOSS_DENSITY_WEIGHT, tp.LOSS_DENSITY_WEIGHT),
        ("HEAD_HIDDEN", sp.HEAD_HIDDEN, tp.HEAD_HIDDEN),
        ("RESIDUAL_HIDDEN", sp.RESIDUAL_HIDDEN, tp.RESIDUAL_HIDDEN),
        ("TRUNK_CHANNELS", sp.TRUNK_CHANNELS, tp.RGB_CHANNELS),
        ("MAX_INGREDIENTS", sp.MAX_INGREDIENTS, tp.MAX_INGREDIENTS),
        ("PARAM_LIMIT", sp.PARAM_LIMIT, tp.PARAM_LIMIT),
    )
    for name, student_value, teacher_value in pairs:
        if student_value != teacher_value:
            raise RuntimeError(
                f"student recipe {name}={student_value!r} drifted from the frozen "
                f"teacher-step value {teacher_value!r}"
            )


class ResidualAdapter(torch.nn.Module):
    """pooled + MLP(pooled). The MLP output starts at zero."""

    def __init__(self, dim: int, hidden: int = sp.ADAPTER_HIDDEN):
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, dim)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return pooled + self.fc2(F.relu(self.fc1(pooled)))


class StudentNet(torch.nn.Module):
    """RGB only. Distillation kinds differ only in the loss and the aux head."""

    def __init__(
        self,
        init_mass: float,
        init_density: list[float],
        pretrained: bool,
        aux_classes: int = 0,
    ):
        super().__init__()
        if len(init_density) != 4:
            raise ValueError("student density init is energy, fat, carb, protein")
        self.trunk = ConvNeXtEncoder(pretrained)
        channels = self.trunk.out_channels
        if channels != sp.TRUNK_CHANNELS:
            raise RuntimeError(f"trunk width {channels} != frozen {sp.TRUNK_CHANNELS}")
        self.geo_adapter = ResidualAdapter(channels)
        self.sem_adapter = ResidualAdapter(channels)
        self.mass_head = MLPHead(channels, 1, [_inv_softplus(init_mass)])
        macro_bias = [_inv_softplus(max(value, 1e-3)) for value in init_density[1:]]
        self.density_head = MLPHead(channels, 3, macro_bias)
        self.residual_head = ResidualHead(channels)
        self.aux_classes = int(aux_classes)
        if self.aux_classes > 0:
            self.aux_head = torch.nn.Linear(channels, self.aux_classes)
            torch.nn.init.zeros_(self.aux_head.weight)
            torch.nn.init.zeros_(self.aux_head.bias)
        else:
            self.aux_head = None

    def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = self.trunk(rgb).mean(dim=(2, 3))
        f_geo = self.geo_adapter(pooled)
        f_sem = self.sem_adapter(pooled)
        mass = F.softplus(self.mass_head(f_geo))
        built = atwater_density(self.density_head(f_sem), self.residual_head(f_sem))
        density = built["density"]
        output = {
            "mass": mass,
            "density": density,
            "yhat": mass * density,
            "delta_cal": built["delta_cal"],
            "f_geo": f_geo,
            "f_sem": f_sem,
            "pooled": pooled,
        }
        if self.aux_head is not None and self.training:
            output["aux_logits"] = self.aux_head(pooled)
        return output


def build_student(
    kind: str,
    init_mass: float,
    init_density: list[float],
    pretrained: bool,
    aux_classes: int,
    expected_params: int = 0,
) -> StudentNet:
    if kind not in sp.KINDS:
        raise RuntimeError(f"unknown student kind {kind}")
    _check_recipe()
    needs_aux = kind in (sp.B2B, sp.B3)
    model = StudentNet(
        init_mass,
        init_density,
        pretrained,
        aux_classes=aux_classes if needs_aux else 0,
    )
    count = count_parameters(model)
    if count >= sp.PARAM_LIMIT:
        raise RuntimeError(f"student {kind} has {count} parameters, at or above {sp.PARAM_LIMIT}")
    if kind in (sp.B0, sp.B2A) and model.aux_head is not None:
        raise RuntimeError(f"{kind} must not carry the aux head")
    if expected_params > 0 and count != expected_params:
        raise RuntimeError(f"student {kind} has {count} parameters, frozen count is {expected_params}")
    return model


def student_parameter_groups(model: StudentNet) -> list[dict]:
    trunk = []
    other = []
    for name, parameter in model.named_parameters():
        if name.startswith("trunk."):
            trunk.append(parameter)
        else:
            other.append(parameter)
    if not trunk or not other:
        raise RuntimeError("student is missing a trunk or an adapter/head group")
    if len(trunk) + len(other) != sum(1 for _ in model.parameters()):
        raise RuntimeError("a student parameter was left out of the learning-rate groups")
    return [
        {"params": trunk, "lr": sp.BACKBONE_LR},
        {"params": other, "lr": sp.HEAD_LR},
    ]


def parameter_snapshot(
    init_mass: float,
    init_density: list[float],
    aux_classes: int,
) -> dict[str, int]:
    counts = {}
    for kind in sp.KINDS:
        model = build_student(kind, init_mass, init_density, False, aux_classes)
        counts[kind] = count_parameters(model)
        del model
    return counts
