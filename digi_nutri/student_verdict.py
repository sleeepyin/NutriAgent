"""Q1 and Q2 verdicts. Both are relative gates against other students.

Q1 asks whether joint distillation beats a plain RGB student trained on the
same recipe. Q2 asks whether joint distillation beats each single-sided
distillation. Every check is a plate-grouped 95% CI of (B3 - comparator) that
must lie entirely below 0. Mass is recorded and is not a gate. There is no
absolute PMAE line on the student step.
"""

from __future__ import annotations

from digi_nutri import student_protocol as sp


def _intervals(block: dict) -> list[dict]:
    found = []
    for nutrient in sp.NUTRIENTS:
        for metric in sp.HEADLINE_METRICS:
            row = block[nutrient][metric]
            found.append(
                {
                    "nutrient": nutrient,
                    "metric": metric,
                    "lo": float(row["lo"]),
                    "hi": float(row["hi"]),
                    "below_zero": bool(float(row["hi"]) < 0.0),
                }
            )
    return found


def _gate(block: dict, label: str) -> dict:
    rows = _intervals(block)
    if len(rows) != sp.N_HEADLINE_INTERVALS:
        raise RuntimeError(
            f"{label} checked {len(rows)} intervals, expected {sp.N_HEADLINE_INTERVALS}"
        )
    failures = [row for row in rows if not row["below_zero"]]
    return {
        "comparator": label,
        "intervals": rows,
        "n_below_zero": len(rows) - len(failures),
        "n_intervals": len(rows),
        "failures": failures,
        "pass": not failures,
    }


def student_verdict(contrasts: dict[str, dict]) -> dict:
    """contrasts maps comparator kind -> {nutrient: {metric: interval}}."""
    missing = [name for name in (sp.B0, sp.B2A, sp.B2B) if name not in contrasts]
    if missing:
        raise RuntimeError(f"student verdict is missing contrasts for {missing}")
    q1_gate = _gate(contrasts[sp.B0], f"{sp.B3} - {sp.B0}")
    q2_gates = [
        _gate(contrasts[sp.B2A], f"{sp.B3} - {sp.B2A}"),
        _gate(contrasts[sp.B2B], f"{sp.B3} - {sp.B2B}"),
    ]
    q2_pass = all(gate["pass"] for gate in q2_gates)
    return {
        "q1": {
            "gate": q1_gate,
            "pass": q1_gate["pass"],
            "verdict": sp.Q1_PASS if q1_gate["pass"] else sp.Q1_FAIL,
        },
        "q2": {
            "gates": q2_gates,
            "pass": q2_pass,
            "verdict": sp.Q2_PASS if q2_pass else sp.Q2_FAIL,
        },
        "overall": {
            "q1": sp.Q1_PASS if q1_gate["pass"] else sp.Q1_FAIL,
            "q2": sp.Q2_PASS if q2_pass else sp.Q2_FAIL,
            "both_pass": bool(q1_gate["pass"] and q2_pass),
            "stops_here": True,
            "next_step": (
                "Both questions stop here either way. A pass does not unlock the "
                "external test, an efficiency claim, or the retired v1 modules; those "
                "need a new docs/STATUS.md and Triste's decision."
            ),
        },
    }
