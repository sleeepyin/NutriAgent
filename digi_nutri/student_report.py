"""Write the student record from the metric files."""

from __future__ import annotations

import json
from pathlib import Path

from digi_nutri import student_protocol as sp


def _fmt(value: float) -> str:
    return f"{float(value):.4f}"


def _table(rows: list[tuple[str, dict]], names: list[str]) -> list[str]:
    header = "| Model | " + " | ".join(name.capitalize() for name in names) + " |"
    align = "|---|" + "|".join(["---:"] * len(names)) + "|"
    lines = [header, align]
    for label, values in rows:
        cells = [label] + [_fmt(values[name]) for name in names]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


NAMES = list(sp.NUTRIENTS) + ["mass"]


def write_report(root: Path) -> None:
    train_path = root / sp.TRAIN_METRICS
    if not train_path.exists():
        return
    train = json.loads(train_path.read_text())
    holdout_path = root / sp.HOLDOUT_METRICS
    lines = [
        "# Student distillation",
        "",
        "Four students, one architecture, one recipe. They differ only in the",
        "distillation term: b0 uses L_task only, b2a adds mass plus geometry,",
        "b2b adds density plus semantics plus the train-time aux head, and b3",
        "uses both paths.",
        "",
        "Every student reads one overhead RGB image at test time: no depth, no",
        "ingredient names, no USDA table, no monocular depth network, and no",
        "teacher. Teacher targets come only from the v4 T_multi whose Q0 passed.",
        "Reported metrics use the EMA weights.",
        "",
        "Recipe: ConvNeXt-Small, 384x384, 60 epochs, AdamW, cosine, batch 32,",
        "DropPath 0.2, RGB-only ColorJitter, Mixup 0.2, EMA 0.999.",
        f"Frozen coefficients: mass {sp.LAMBDA_MASS}, geo {sp.LAMBDA_GEO}, "
        f"density {sp.LAMBDA_DENSITY}, sem {sp.LAMBDA_SEM}, aux {sp.LAMBDA_AUX}.",
        "",
        "Parameter counts: "
        + ", ".join(f"{kind} {int(count)}" for kind, count in train["param_counts"].items())
        + ".",
        "",
        "Train metrics are not a gate.",
        "",
        "## Train metrics",
        "",
        "Eval mode, no augmentation, kept official train plates.",
        "",
        "### MAE",
        "",
        *_table([(kind, train["mae"][kind]) for kind in sp.KINDS], NAMES),
        "",
        "### Dataset PMAE",
        "",
        *_table([(kind, train["dataset_pmae"][kind]) for kind in sp.KINDS], NAMES),
        "",
    ]
    if holdout_path.exists():
        holdout = json.loads(holdout_path.read_text())
        q1 = holdout["q1"]
        q2 = holdout["q2"]["q2"]
        overall = holdout["q2"]["overall"]
        lines.extend(
            [
                "## Official holdout",
                "",
                f"Split `official_depth_test`, n={holdout['n']}, groups={holdout['n_groups']}.",
                "Eval mode, no augmentation. One read for this step, covering all four students.",
                "Plate nutrition is predicted mass times predicted density.",
                "",
                "### MAE",
                "",
                *_table([(kind, holdout["mae"][kind]) for kind in sp.KINDS], NAMES),
                "",
                "### Dataset PMAE",
                "",
                *_table([(kind, holdout["dataset_pmae"][kind]) for kind in sp.KINDS], NAMES),
                "",
                "### Per-plate PMAE",
                "",
                *_table([(kind, holdout["plate_pmae"][kind]) for kind in sp.KINDS], NAMES),
                "",
                "### Q1: B3 against the plain RGB student",
                "",
                "Each row is the 95% plate-grouped CI of (b3 - b0).",
                "An interval counts only when its upper end is strictly below 0.",
                "",
                "| Nutrient | Metric | Lo | Hi | Below 0 |",
                "|---|---|---:|---:|---|",
            ]
        )
        for row in q1["gate"]["intervals"]:
            flag = "yes" if row["below_zero"] else "no"
            lines.append(
                f"| {row['nutrient']} | {row['metric']} | {row['lo']:.6f} | {row['hi']:.6f} | {flag} |"
            )
        lines.extend(
            [
                "",
                f"Intervals below zero: {q1['gate']['n_below_zero']} / {q1['gate']['n_intervals']}.",
                f"Q1: `{q1['verdict']}`.",
                "",
                "### Q2: B3 against each single-sided student",
                "",
            ]
        )
        for gate in q2["gates"]:
            lines.extend(
                [
                    f"#### b3 - {gate['comparator'].split(' - ')[-1]}",
                    "",
                    "| Nutrient | Metric | Lo | Hi | Below 0 |",
                    "|---|---|---:|---:|---|",
                ]
            )
            for row in gate["intervals"]:
                flag = "yes" if row["below_zero"] else "no"
                lines.append(
                    f"| {row['nutrient']} | {row['metric']} | {row['lo']:.6f} | {row['hi']:.6f} | {flag} |"
                )
            lines.extend(
                [
                    "",
                    f"Intervals below zero: {gate['n_below_zero']} / {gate['n_intervals']}.",
                    "",
                ]
            )
        lines.extend(
            [
                f"Q2: `{q2['verdict']}`.",
                "",
                "### Mass intervals (recorded, not a gate)",
                "",
            ]
        )
        for comparator, block in holdout["mass_intervals"].items():
            lines.append(f"#### b3 - {comparator}")
            lines.append("")
            lines.append("| Metric | Lo | Hi | Below 0 |")
            lines.append("|---|---:|---:|---|")
            for metric, row in block.items():
                flag = "yes" if row["below_zero"] else "no"
                lines.append(f"| {metric} | {row['lo']:.6f} | {row['hi']:.6f} | {flag} |")
            lines.append("")
        lines.extend(
            [
                "### Stopping",
                "",
                f"Q1 `{overall['q1']}`, Q2 `{overall['q2']}`.",
                f"Both questions stop here: {overall['both_pass']}.",
                "No absolute PMAE line is set on the student step, no external test,",
                "and no efficiency or speed claim. Plan B stays locked.",
                "",
            ]
        )
    else:
        lines.extend(["## Official holdout", "", "Not run yet.", ""])
    path = root / sp.REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
