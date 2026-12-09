from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import requests
import wfdb
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CINC_URL = "https://physionet.org/files/challenge-2017/1.0.0/training2017.zip"


def download_wfdb(database: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading PhysioNet/{database} to {destination}")
    wfdb.dl_database(database, str(destination), keep_subdirs=True, overwrite=False)


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if root != target and root not in target.parents:
            raise RuntimeError(f"Unsafe path in archive: {member.filename}")
    archive.extractall(destination)


def _valid_zip(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def _download_resumable(url: str, output: Path) -> None:
    if _valid_zip(output):
        print(f"Using verified archive {output}")
        return
    if output.exists():
        corrupt = output.with_name(output.name + ".corrupt")
        suffix = 1
        while corrupt.exists():
            corrupt = output.with_name(output.name + f".corrupt.{suffix}")
            suffix += 1
        output.replace(corrupt)
        print(f"Moved invalid archive to {corrupt}")

    partial = output.with_name(output.name + ".part")
    downloaded = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
    print(f"Downloading {url} to {output} (resume from {downloaded} bytes)")
    with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        resumed = downloaded > 0 and response.status_code == 206
        if not resumed:
            downloaded = 0
        mode = "ab" if resumed else "wb"
        content_length = int(response.headers.get("content-length", 0))
        total = downloaded + content_length if content_length else None
        with partial.open(mode) as handle, tqdm(
            total=total,
            initial=downloaded,
            unit="B",
            unit_scale=True,
            desc="CinC2017",
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    progress.update(len(chunk))
    partial.replace(output)
    if not _valid_zip(output):
        raise RuntimeError(
            f"Downloaded file failed ZIP verification: {output}. Re-run to resume/re-download."
        )


def download_cinc2017(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / "training2017.zip"
    _download_resumable(CINC_URL, archive_path)
    print(f"Extracting {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        _safe_extract(archive, destination)
    # The reference file is occasionally distributed next to, rather than inside, the zip.
    reference_url = "https://physionet.org/files/challenge-2017/1.0.0/REFERENCE-v3.csv"
    reference_path = destination / "REFERENCE-v3.csv"
    if not reference_path.exists() and not list(destination.rglob("REFERENCE-v3.csv")):
        with requests.get(reference_url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with reference_path.open("wb") as handle:
                shutil.copyfileobj(response.raw, handle)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download the datasets used by AF-PINN-Gen")
    parser.add_argument(
        "dataset", nargs="+", choices=["ltafdb", "afdb", "cinc2017", "all"], help="Dataset(s)"
    )
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    requested = {"ltafdb", "afdb", "cinc2017"} if "all" in args.dataset else set(args.dataset)
    root = args.root.resolve()
    if "ltafdb" in requested:
        download_wfdb("ltafdb", root / "ltafdb")
    if "afdb" in requested:
        download_wfdb("afdb", root / "afdb")
    if "cinc2017" in requested:
        download_cinc2017(root / "cinc2017")
    print(f"Data root: {root}")


if __name__ == "__main__":
    main()
