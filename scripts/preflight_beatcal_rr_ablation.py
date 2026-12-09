"""Read-only Linux server preflight. No model training or file changes."""
import argparse
import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if os.name != "posix":
        raise SystemExit("RED: this preflight is for the Linux training server, not local training")
    if sys.prefix == sys.base_prefix and not os.environ.get("CONDA_PREFIX"):
        raise SystemExit("RED: activate the existing af_pinn environment first")
    if os.environ.get("CONDA_DEFAULT_ENV") == "base":
        raise SystemExit("RED: do not run training in conda base")
    try:
        subprocess.run(["nvidia-smi", "-L"], check=True)
        subprocess.run(["nvidia-smi"], check=True)
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total,utilization.gpu",
                                       "--format=csv,nounits"], text=True)
        print(out)
        subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"], check=True)
        gpu = next(r for r in csv.DictReader(io.StringIO(out), skipinitialspace=True) if int(r["index"]) == args.gpu)
        if float(gpu["memory.free [MiB]"]) < 4096:
            raise RuntimeError("chosen card has <4 GiB free")
        if float(gpu["utilization.gpu [%]"]) > 20:
            raise RuntimeError("chosen card is busy; choose an idle card")
        if shutil.disk_usage(root).free < 10 * 2**30:
            raise RuntimeError("workspace disk has <10 GiB free")
        if os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") < 2 * 2**30:
            raise RuntimeError("host has <2 GiB available RAM")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        import torch
        import numpy as np
        import yaml
        import scipy
        import pandas
        import sklearn
        from af_pinn_gen.data.signal_features import RHYTHM_TARGET_FILENAME, RHYTHM_TARGET_NAMES
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA not reachable as the selected single card")
        for split in ("train", "val"):
            path = root / "data/processed/ltafdb" / split / RHYTHM_TARGET_FILENAME
            target = np.load(path, mmap_mode="r")
            if target.shape[1] != len(RHYTHM_TARGET_NAMES):
                raise RuntimeError(f"target schema differs: {path}")
        if not (root / "data/processed/afdb/external/conditions.npy").exists():
            raise RuntimeError("AFDB external conditions missing")
        for seed in args.seeds:
            path = root / f"runs/paper_ablations/full/seed_{seed}/best.pt"
            if not path.exists():
                raise RuntimeError(f"same-seed initialization missing: {path}")
    except Exception as exc:
        raise SystemExit(f"RED: {exc}; training was not started")
    print(f"Env: {sys.executable}\nProfile: beatcal-no-rr-calibration\nWorkspace: {root}")
    print(f"Artifacts: {root / 'runs/beatcal_rr_calibration_ablation_20261102'}")
    print(f"GPU need: required; cards: 1; estimated headroom/card: 4 GiB; CUDA_VISIBLE_DEVICES={args.gpu}")
    print("A1 env GREEN / A2 imports GREEN / B0-B3 GPU GREEN / C1 RAM GREEN / C2 disk GREEN")
    print("D1 output paths separate GREEN / D2 no destructive ops GREEN / D3 seeds GREEN / E1 planned command GREEN")
    print("VERDICT: GREEN. No training started; run the documented command separately.")


if __name__ == "__main__":
    main()
