"""Student step: RGB-only inputs, frozen loss, Q1/Q2 rule, parameter cap."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from digi_nutri import student_protocol as sp
from digi_nutri.student_data import assert_no_forbidden_inputs, mix_student_batch
from digi_nutri.student_loss import StudentLoss, TERMS, uses
from digi_nutri.student_models import (
    StudentNet,
    build_student,
    parameter_snapshot,
    student_parameter_groups,
)
from digi_nutri.student_verdict import student_verdict
from digi_nutri.models import count_parameters


INIT_MASS = 218.0
INIT_DENSITY = [1.16, 0.058, 0.088, 0.083]
AUX = sp.AUX_CLASSES


def _fake_batch(batch_size: int = 2, seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        "dish_id": [f"dish_{index}" for index in range(batch_size)],
        "group_id": [f"dish_{index}" for index in range(batch_size)],
        "rgb": torch.randn(batch_size, 3, 64, 64, generator=generator),
        "nutrition": torch.rand(batch_size, 4, generator=generator) * 100,
        "mass": torch.rand(batch_size, generator=generator) * 300 + 10,
        "mass_t": torch.rand(batch_size, generator=generator) * 300 + 10,
        "density_t": torch.rand(batch_size, 4, generator=generator),
        "f_geo_t": torch.randn(batch_size, sp.TRUNK_CHANNELS, generator=generator),
        "f_sem_t": torch.randn(batch_size, sp.TRUNK_CHANNELS, generator=generator),
        "ing_multihot": (torch.rand(batch_size, AUX, generator=generator) > 0.99).float(),
    }


class StudentProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {
            kind: build_student(kind, INIT_MASS, INIT_DENSITY, False, AUX).eval()
            for kind in sp.KINDS
        }

    def test_parameter_cap_and_shared_architecture(self):
        counts = parameter_snapshot(INIT_MASS, INIT_DENSITY, AUX)
        self.assertEqual(counts[sp.B0], counts[sp.B2A])
        self.assertEqual(counts[sp.B2B], counts[sp.B3])
        self.assertGreater(counts[sp.B2B], counts[sp.B0])
        for kind, value in counts.items():
            self.assertLess(value, sp.PARAM_LIMIT, kind)

    def test_aux_head_only_on_the_semantic_students(self):
        self.assertIsNone(self.models[sp.B0].aux_head)
        self.assertIsNone(self.models[sp.B2A].aux_head)
        self.assertIsNotNone(self.models[sp.B2B].aux_head)
        self.assertIsNotNone(self.models[sp.B3].aux_head)

    def test_forward_is_rgb_only_and_keeps_the_product(self):
        rgb = torch.randn(2, 3, 64, 64)
        for kind, model in self.models.items():
            with torch.no_grad():
                output = model(rgb)
            self.assertEqual(set(output["yhat"].shape), {2, 4})
            self.assertTrue(torch.allclose(output["yhat"], output["mass"] * output["density"]))
            macros = output["density"][:, 1:]
            expected = 9 * macros[:, 0] + 4 * macros[:, 1] + 4 * macros[:, 2]
            expected = expected + output["delta_cal"].reshape(-1)
            self.assertTrue(torch.allclose(output["density"][:, 0], expected, atol=1e-5))

    def test_adapters_start_as_identity(self):
        rgb = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            output = self.models[sp.B3](rgb)
        self.assertTrue(torch.allclose(output["f_geo"], output["pooled"], atol=1e-6))
        self.assertTrue(torch.allclose(output["f_sem"], output["pooled"], atol=1e-6))

    def test_learning_rate_groups_split_trunk_from_heads(self):
        model = self.models[sp.B3]
        groups = student_parameter_groups(model)
        self.assertEqual(groups[0]["lr"], sp.BACKBONE_LR)
        self.assertEqual(groups[1]["lr"], sp.HEAD_LR)
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        trunk = [names[id(p)] for p in groups[0]["params"]]
        heads = [names[id(p)] for p in groups[1]["params"]]
        self.assertTrue(all(name.startswith("trunk.") for name in trunk))
        self.assertIn("mass_head.fc2.weight", heads)
        self.assertIn("aux_head.weight", heads)
        self.assertEqual(len(trunk) + len(heads), sum(1 for _ in model.parameters()))

    def test_loss_terms_per_kind(self):
        self.assertEqual(TERMS[sp.B0], ())
        self.assertEqual(set(TERMS[sp.B2A]), {"mass", "geo"})
        self.assertEqual(set(TERMS[sp.B2B]), {"density", "sem", "aux"})
        self.assertEqual(set(TERMS[sp.B3]), {"mass", "geo", "density", "sem", "aux"})
        self.assertFalse(uses(sp.B2A, "density"))
        self.assertTrue(uses(sp.B3, "aux"))

    def test_plain_student_objective_is_task_plus_residual(self):
        loss_fn = StudentLoss([2.0, 4.0, 8.0, 16.0], 10.0)
        batch = _fake_batch()
        with torch.no_grad():
            output = self.models[sp.B0](batch["rgb"])
        total, parts = loss_fn(sp.B0, output, batch, batch["mass"], batch["nutrition"])
        expected = loss_fn.task(
            output["mass"],
            output["density"],
            batch["mass"],
            batch["nutrition"],
            output["delta_cal"],
        )
        self.assertTrue(torch.allclose(total, expected))
        self.assertEqual(set(parts), {"task"})

    def test_distilled_loss_adds_every_declared_group(self):
        loss_fn = StudentLoss([2.0, 4.0, 8.0, 16.0], 218.0)
        batch = _fake_batch()
        model = self.models[sp.B3]
        model.train()
        try:
            output = model(batch["rgb"])
        finally:
            model.eval()
        total, parts = loss_fn(sp.B3, output, batch, batch["mass"], batch["nutrition"])
        self.assertEqual(set(parts), {"task", "mass", "geo", "density", "sem", "aux"})
        plain, _ = loss_fn(sp.B0, output, batch, batch["mass"], batch["nutrition"])
        self.assertGreater(float(total), float(plain))
        for name in ("mass", "geo", "density", "sem", "aux"):
            self.assertGreater(parts[name], 0.0, name)
        # The mass term is normalised by sigma_M, so it cannot swamp L_task.
        self.assertLess(parts["mass"], 1.0)

    def test_aux_head_is_dropped_at_test_time(self):
        rgb = torch.randn(2, 3, 64, 64)
        for kind in (sp.B2B, sp.B3):
            model = self.models[kind]
            model.train()
            try:
                with torch.no_grad():
                    training_output = model(rgb)
            finally:
                model.eval()
            self.assertIn("aux_logits", training_output, kind)
            with torch.no_grad():
                eval_output = model(rgb)
            self.assertNotIn("aux_logits", eval_output, kind)
            self.assertEqual(tuple(eval_output["yhat"].shape), (2, 4))

    def test_mixup_is_shared_and_rejects_depth(self):
        batch = _fake_batch(batch_size=4, seed=3)
        mixed = mix_student_batch(batch)
        for key in ("rgb", "nutrition", "mass", "mass_t", "density_t", "f_geo_t", "f_sem_t"):
            self.assertEqual(mixed[key].shape, batch[key].shape, key)
        self.assertGreaterEqual(float(mixed["ing_multihot"].min()), 0.0)
        self.assertLessEqual(float(mixed["ing_multihot"].max()), 1.0)
        assert_no_forbidden_inputs(mixed)
        bad = dict(mixed)
        bad["height"] = torch.zeros(4, 3, 8, 8)
        with self.assertRaises(RuntimeError):
            assert_no_forbidden_inputs(bad)

    def test_aux_labels_are_soft_after_mixup(self):
        batch = _fake_batch(batch_size=8, seed=5)
        batch["ing_multihot"] = torch.zeros(8, AUX)
        batch["ing_multihot"][:, 0] = 1.0
        mixed = mix_student_batch(batch, alpha=0.2)
        values = mixed["ing_multihot"][:, 0]
        self.assertTrue(torch.all(values >= 0.0) and torch.all(values <= 1.0))

    def test_frozen_coefficients(self):
        self.assertEqual(sp.LAMBDA_MASS, 0.5)
        self.assertEqual(sp.LAMBDA_GEO, 0.1)
        self.assertEqual(sp.LAMBDA_DENSITY, 0.5)
        self.assertEqual(sp.LAMBDA_SEM, 0.1)
        self.assertEqual(sp.LAMBDA_AUX, 0.2)
        self.assertEqual(sp.N_HEADLINE_INTERVALS, 12)
        self.assertEqual(sp.BOOTSTRAP_SAMPLES, 2000)
        self.assertEqual(sp.BOOTSTRAP_SEED, 20261125)


def _row(hi: float) -> dict:
    return {"lo": hi - 1.0, "hi": hi}


def _contrasts(b3_vs_b0: float, b3_vs_b2a: float, b3_vs_b2b: float) -> dict:
    def block(hi: float) -> dict:
        return {
            nutrient: {metric: _row(hi) for metric in sp.HEADLINE_METRICS}
            for nutrient in ("energy", "fat", "carb", "protein")
        }

    return {
        sp.B0: block(b3_vs_b0),
        sp.B2A: block(b3_vs_b2a),
        sp.B2B: block(b3_vs_b2b),
    }


class StudentVerdictTests(unittest.TestCase):
    def test_both_questions_pass(self):
        verdict = student_verdict(_contrasts(-0.1, -0.1, -0.1))
        self.assertTrue(verdict["q1"]["pass"])
        self.assertTrue(verdict["q2"]["pass"])
        self.assertTrue(verdict["overall"]["both_pass"])
        self.assertEqual(verdict["q1"]["verdict"], sp.Q1_PASS)
        self.assertEqual(verdict["q2"]["verdict"], sp.Q2_PASS)
        for gate in verdict["q2"]["gates"]:
            self.assertEqual(gate["n_intervals"], 12)
            self.assertEqual(gate["n_below_zero"], 12)

    def test_any_touching_zero_fails(self):
        straight = student_verdict(_contrasts(0.0, -0.1, -0.1))
        self.assertFalse(straight["q1"]["pass"])
        self.assertEqual(straight["q1"]["verdict"], sp.Q1_FAIL)

    def test_joint_must_win_both_sides(self):
        verdict = student_verdict(_contrasts(-0.1, -0.1, 0.5))
        self.assertTrue(verdict["q1"]["pass"])
        self.assertFalse(verdict["q2"]["pass"])
        self.assertEqual(verdict["q2"]["verdict"], sp.Q2_FAIL)
        self.assertFalse(verdict["overall"]["both_pass"])

    def test_mass_is_not_in_the_gate(self):
        verdict = student_verdict(_contrasts(-0.1, -0.1, -0.1))
        for gate in [verdict["q1"]["gate"], *verdict["q2"]["gates"]]:
            self.assertEqual(len(gate["intervals"]), 12)
            self.assertNotIn("mass", {row["nutrient"] for row in gate["intervals"]})

    def test_snapshot_carries_the_rule_and_no_absolute_line(self):
        snap = sp.snapshot()
        self.assertIn("stably", snap["pass_rule"])
        self.assertIn("13.5/15.5", snap["absolute_gate"])
        self.assertFalse(snap["hard_atwater"])
        self.assertEqual(snap["external_test"], "still locked")
        self.assertEqual(snap["plan_b"], "still locked")


if __name__ == "__main__":
    unittest.main()
