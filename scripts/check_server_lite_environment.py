"""Check the existing server environment; install only missing small dependencies on request."""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import re
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = {"numpy": "numpy>=1.24,<3", "scipy": "scipy>=1.10,<2",
                "einops": "einops>=0.6,<1", "opt_einsum": "opt-einsum>=3.3,<4"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-missing", action="store_true")
    parser.add_argument("--require-data", action="store_true")
    args = parser.parse_args()
    try:
        import torch
    except ImportError as error:
        raise SystemExit("Activate the original server environment first: conda activate af_pinn") from error
    version = tuple(int(x) for x in re.match(r"(\d+)\.(\d+)", torch.__version__).groups())
    if version < (2, 2):
        raise SystemExit(f"torch >= 2.2 is required; current torch is {torch.__version__}. No packages were replaced.")
    missing = []
    for module, requirement in DEPENDENCIES.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(requirement)
    if missing:
        if not args.install_missing:
            raise SystemExit("Missing dependencies: " + ", ".join(missing)
                             + ". Rerun with --install-missing to install only these packages.")
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from af_pinn_gen.lite_baselines.models import verify_vendor
    for name in ("pulse2pulse", "sssd_ecg"):
        source = verify_vendor(name)
        print(f"Verified {source['repo']} @ {source['commit']}")
    if args.require_data:
        import json
        from af_pinn_gen.lite_baselines.data import Windows, check_record_overlap
        settings = json.loads((PROJECT_ROOT / "configs/server_lite_baselines.json").read_text())["server_lite"]
        root = PROJECT_ROOT / "data/processed/ltafdb"
        check_record_overlap(root)
        for split in ("train", "val"):
            print(f"LTAFDB {split}: {len(Windows(root, split, settings, True))} windows")
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/run_lightweight_comparisons.py"), "doctor"],
                   cwd=PROJECT_ROOT, check=True)
    print("Existing server environment is ready; its PyTorch installation was preserved.")


if __name__ == "__main__":
    main()
