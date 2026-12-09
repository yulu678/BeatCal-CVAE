from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def count(root: Path, pattern: str) -> int:
    return sum(1 for _ in root.rglob(pattern)) if root.exists() else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Check downloaded PhysioNet files before preprocessing")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    args = parser.parse_args()
    root = args.root.resolve()

    ltafdb = root / "ltafdb"
    afdb = root / "afdb"
    cinc = root / "cinc2017"
    results = {
        "ltafdb": {
            "hea": count(ltafdb, "*.hea"),
            "dat": count(ltafdb, "*.dat"),
            "atr": count(ltafdb, "*.atr"),
            "qrs": count(ltafdb, "*.qrs"),
        },
        "afdb": {
            "hea": count(afdb, "*.hea"),
            "dat": count(afdb, "*.dat"),
            "atr": count(afdb, "*.atr"),
            "qrs": count(afdb, "*.qrs"),
        },
        "cinc2017": {
            "mat": count(cinc, "*.mat"),
            "reference": count(cinc, "REFERENCE-v3.csv") + count(cinc, "REFERENCE.csv"),
        },
    }
    print(f"Raw root: {root}")
    for dataset, values in results.items():
        print(f"{dataset:10s} " + " ".join(f"{key}={value}" for key, value in values.items()))

    problems = []
    if results["ltafdb"]["hea"] < 84 or results["ltafdb"]["dat"] < 84:
        problems.append("LTAFDB should contain 84 signal records (.hea/.dat).")
    if results["ltafdb"]["atr"] < 84:
        problems.append("LTAFDB rhythm annotations (.atr) are incomplete.")
    if results["afdb"]["hea"] < 23 or results["afdb"]["dat"] < 23:
        problems.append("AFDB should contain 23 available signal records (.hea/.dat).")
    if results["afdb"]["atr"] < 23:
        problems.append("AFDB rhythm annotations (.atr) are incomplete.")
    if results["cinc2017"]["mat"] < 8528:
        problems.append("CinC2017 public training set should contain 8528 .mat recordings.")
    if results["cinc2017"]["reference"] < 1:
        problems.append("CinC2017 REFERENCE-v3.csv/REFERENCE.csv is missing.")

    if problems:
        print("\nFAILED:")
        for problem in problems:
            print(f"- {problem}")
        raise SystemExit(1)
    print("\nRaw dataset check: PASS")


if __name__ == "__main__":
    main()

