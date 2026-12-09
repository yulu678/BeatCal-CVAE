"""Collect result records without weights or raw ECG archives."""
import argparse,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,default=Path.cwd());p.add_argument('--runs',type=Path,required=True)
p.add_argument('--output',type=Path,default=Path('BeatCal_Review_Returned_Results_20261103.zip'));a=p.parse_args()
root=a.project_root.resolve();runs=a.runs.resolve();output=a.output.resolve()
if not runs.is_relative_to(root/'runs') or not output.is_relative_to(root):raise ValueError('Use project/runs input and project-local output')
files=[v for v in runs.rglob('*') if v.is_file() and v.suffix.lower() in {'.csv','.json','.yaml','.md','.txt'}]
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(path,f'{runs.name}/{path.relative_to(runs).as_posix()}')
with zipfile.ZipFile(output) as z:assert z.testzip() is None
print(output,len(files),'records; no model weights or raw waveform archives')
