"""Called by suite.py in the existing af_pinn server environment."""
import argparse, os, sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--variant',required=True)
args,rest=p.parse_known_args();sys.path.insert(0,str(args.project_root.resolve()/'src'))
os.chdir(args.project_root)
from review_runtime import install
install(args.variant)
from af_pinn_gen.train import main
sys.argv=[sys.argv[0],*rest];main()
