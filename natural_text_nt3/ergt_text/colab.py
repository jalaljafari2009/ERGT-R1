"""Keep results safe on Colab and bring them back.

    python -m ergt_text.colab restore   # Drive -> package (at the start of a session)
    python -m ergt_text.colab mirror    # package -> Drive (after every stage)
    python -m ergt_text.colab zip       # ERGT_NT3_results_<utc>.zip with package-relative paths

The Drive folder is taken from the environment variable ERGT_NT_DRIVE; without it
`restore` and `mirror` do nothing. A disconnected session continues where it
stopped, because every stage skips the runs that already have a DONE file.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

from .runtime import PACKAGE_ROOT

SYNCED = ("results", "config", "data/nt3/panels")


def _drive() -> Path | None:
    value = os.environ.get("ERGT_NT_DRIVE", "")
    return Path(value) if value else None


def _copy_newer(source: Path, target: Path) -> int:
    copied = 0
    if not source.exists():
        return 0
    for path in source.rglob("*"):
        if path.is_dir() or "__pycache__" in path.parts or any(part.startswith("_tiny") for part in path.parts):
            continue
        destination = target / path.relative_to(source)
        if (not destination.exists() or destination.stat().st_size != path.stat().st_size
                or destination.stat().st_mtime < path.stat().st_mtime):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            copied += 1
    return copied


def mirror() -> int:
    root = _drive()
    return 0 if root is None else sum(_copy_newer(PACKAGE_ROOT / name, root / name) for name in SYNCED)


def restore() -> int:
    root = _drive()
    return 0 if root is None else sum(_copy_newer(root / name, PACKAGE_ROOT / name) for name in SYNCED)


def make_zip() -> Path:
    target = PACKAGE_ROOT / f"ERGT_NT3_results_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in SYNCED:
            if not (PACKAGE_ROOT / name).exists():
                continue
            for path in sorted((PACKAGE_ROOT / name).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and "_tiny" not in path.as_posix() \
                        and "/_dev/" not in path.as_posix():
                    archive.write(path, path.relative_to(PACKAGE_ROOT).as_posix())
    return target


def main(argv=None) -> int:
    command = (argv or sys.argv[1:] or ["zip"])[0]
    if command == "restore":
        print(f"restored {restore()} files")
    elif command == "mirror":
        print(f"mirrored {mirror()} files")
    elif command == "zip":
        print(make_zip())
    else:
        raise SystemExit("usage: python -m ergt_text.colab restore|mirror|zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
