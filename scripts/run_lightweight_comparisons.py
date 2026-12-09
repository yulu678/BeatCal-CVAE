"""Run the lightweight model CLI from the original project directory."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from af_pinn_gen.lite_baselines.cli import main


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Resume with the same arguments plus --resume.", file=sys.stderr)
        raise SystemExit(130)
