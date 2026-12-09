from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_final_paper_package.py"
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))
SPEC = importlib.util.spec_from_file_location("build_final_paper_package", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _row(generator_seed: int, classifier_seed: int, mode: str, value: float):
    return {
        "generator_seed": generator_seed,
        "classifier_seed": classifier_seed,
        "seed": classifier_seed,
        "mode": mode,
        "macro_f1": value,
        "auroc": value + 0.01,
        "sensitivity": value - 0.01,
        "specificity": value + 0.02,
    }


def test_tstr_baselines_are_not_triplicated():
    results = []
    for generator_seed in [42, 123, 2026]:
        for classifier_seed, baseline in [(42, 0.80), (123, 0.82), (2026, 0.84)]:
            for mode in MODULE.TSTR_MODES:
                value = baseline
                if mode in MODULE.GENERATOR_DEPENDENT_MODES:
                    value += generator_seed / 100000.0
                results.append(_row(generator_seed, classifier_seed, mode, value))

    table = MODULE._tstr_table(results)
    by_name = {row["Training data"]: row for row in table}

    assert by_name["Real"]["n"] == 3
    assert by_name["Real"]["Analysis unit"] == "classifier seed"
    assert by_name["Real + synthetic AF"]["n"] == 3
    assert "generator seed" in by_name["Real + synthetic AF"]["Analysis unit"]


def test_repeated_baseline_mismatch_is_rejected():
    results = []
    for generator_seed in [42, 123, 2026]:
        for classifier_seed in [42, 123, 2026]:
            for mode in MODULE.TSTR_MODES:
                value = 0.8
                if mode == "real" and generator_seed == 2026:
                    value = 0.7
                results.append(_row(generator_seed, classifier_seed, mode, value))

    with pytest.raises(ValueError, match="Repeated baseline"):
        MODULE._tstr_table(results)


def test_paired_deltas_average_classifier_seeds_within_generator():
    results = []
    for generator_seed in [42, 123, 2026]:
        gain = {42: 0.01, 123: 0.02, 2026: 0.03}[generator_seed]
        for classifier_seed in [42, 123, 2026]:
            for mode in MODULE.TSTR_MODES:
                value = 0.8
                if mode in {"augmented", "low_real_augmented"}:
                    value += gain
                results.append(_row(generator_seed, classifier_seed, mode, value))

    table = MODULE._paired_tstr_table(results)
    row = next(item for item in table if item["Comparison"] == "Augmented - real")
    assert row["n"] == 3
    assert row["Delta macro_f1"] == "0.020 +/- 0.010"
