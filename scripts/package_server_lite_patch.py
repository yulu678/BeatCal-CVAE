"""Build a source-only, project-root server patch after local verification."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tarfile
import xml.etree.ElementTree as ET
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = PROJECT_ROOT / "verification/server_lite"
NAMED_FILES = [
    "SERVER_LITE_BASELINES_CN.md",
    "configs/server_lite_baselines.json",
    "configs/server_lite_requirements.txt",
    "scripts/check_server_lite_environment.py",
    "scripts/setup_server_lite.sh",
    "scripts/run_lightweight_comparisons.py",
    "scripts/run_server_lite_suite.py",
    "scripts/package_server_lite_patch.py",
    "tests/test_server_lite_baselines.py",
    "tests/test_server_lite_suite.py",
]


def main():
    xml = PROJECT_ROOT / "tmp/server_lite_release_final.xml"
    smoke = PROJECT_ROOT / "runs/_smoke/server_lite_release/smoke_server_lite_cpu.json"
    suites = ET.parse(xml).getroot().findall("testsuite")
    tests = sum(int(s.get("tests", 0)) for s in suites)
    failures = sum(int(s.get("failures", 0)) + int(s.get("errors", 0)) for s in suites)
    assert tests == 20 and failures == 0, "A clean 20-test run is required before packaging"
    smoke_data = json.loads(smoke.read_text())
    assert len(smoke_data["results"]) == 5 and all(row["passed"] for row in smoke_data["results"])
    VERIFICATION.mkdir(parents=True, exist_ok=True)
    shutil.copy2(xml, VERIFICATION / "pytest.xml")
    shutil.copy2(smoke, VERIFICATION / smoke.name)
    report = {
        "purpose": "source-level implementation verification, not scientific experiment results",
        "platform": platform.platform(), "device": "cpu", "tests": tests, "failures": failures,
        "test_seconds": sum(float(s.get("time", 0)) for s in suites),
        "cuda_verified": False, "linux_execution_verified": False,
        "real_training_run": False, "existing_formal_models_modified": False,
        "coverage": ["2500-point forward/backward", "official S4 nonzero gradients",
                     "checkpoint/generation reload", "completed-epoch deterministic CPU resume",
                     "record split overlap detection", "conditional target row alignment",
                     "existing archive protection", "suite dry-run", "sample-standard-deviation summaries",
                     "matched/train-prior report isolation"],
    }
    (VERIFICATION / "TEST_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    paths = [PROJECT_ROOT / name for name in NAMED_FILES]
    for directory in (PROJECT_ROOT / "src/af_pinn_gen/lite_baselines", VERIFICATION):
        paths += [p for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                  and p.suffix != ".pyc" and p.name != "PATCH_SHA256.json"]
    paths = sorted(set(paths))
    manifest = {}
    for path in paths:
        name = path.relative_to(PROJECT_ROOT).as_posix()
        content = path.read_bytes()
        if path.suffix == ".py":
            ast.parse(content.decode("utf-8-sig"), filename=name)
        if path.suffix == ".sh":
            assert b"\r" not in content and content.startswith(b"#!/usr/bin/env bash\n")
        manifest[name] = hashlib.sha256(content).hexdigest()
    manifest_path = VERIFICATION / "PATCH_SHA256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if manifest_path not in paths:
        paths.append(manifest_path)
    stem = PROJECT_ROOT / "af_pinn_server_lite_baselines_20261026"
    with tarfile.open(str(stem) + ".tar.gz", "w:gz") as archive:
        for path in paths:
            info = archive.gettarinfo(str(path), arcname=path.relative_to(PROJECT_ROOT).as_posix())
            info.mode = 0o755 if path.suffix == ".sh" else 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with path.open("rb") as handle:
                archive.addfile(info, handle)
    with zipfile.ZipFile(str(stem) + ".zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    with tarfile.open(str(stem) + ".tar.gz") as archive:
        names = archive.getnames()
        assert len(names) == len(paths) and all(not n.startswith("/") and ".." not in Path(n).parts for n in names)
        for name, digest in manifest.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest
    with zipfile.ZipFile(str(stem) + ".zip") as archive:
        assert archive.testzip() is None
    for suffix in (".tar.gz", ".zip"):
        path = Path(str(stem) + suffix)
        print(f"{path}: {path.stat().st_size:,} bytes; {len(paths)} files")


if __name__ == "__main__":
    main()
