"""Download and local cache helpers for open-source STT models."""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable


def dir_size_mb(path: Path) -> float:
    """Compute total file size inside a directory or single file in MB."""
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def download_and_extract_tar_bz2(
    url: str,
    target_dir: Path,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Download a .tar.bz2 archive safely and extract it into target_dir."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    archive_path = target_dir.with_suffix(".tar.bz2.tmp")
    extract_tmp = target_dir.with_name(target_dir.name + ".extracting")

    if extract_tmp.exists():
        shutil.rmtree(extract_tmp, ignore_errors=True)

    try:
        if progress_cb:
            progress_cb(0.02, f"Connecting to {url.split('/')[-1]}...")

        req = urllib.request.Request(url, headers={"User-Agent": "STT-Benchmark-Lab/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            total_size = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 256 * 1024
            with open(archive_path, "wb") as fh:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb and total_size > 0:
                        pct = min(0.85, 0.02 + 0.83 * (downloaded / total_size))
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total_size / (1024 * 1024)
                        progress_cb(pct, f"Downloading {mb_done:.1f} / {mb_tot:.1f} MB")

        if progress_cb:
            progress_cb(0.88, "Extracting archive...")

        extract_tmp.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=extract_tmp)

        # If archive extracted a single top-level folder, hoist its contents
        children = [p for p in extract_tmp.iterdir()]
        source_root = children[0] if len(children) == 1 and children[0].is_dir() else extract_tmp

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(str(source_root), str(target_dir))

        if progress_cb:
            progress_cb(1.0, "Ready")
        return target_dir
    finally:
        if archive_path.exists():
            archive_path.unlink(missing_ok=True)
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
