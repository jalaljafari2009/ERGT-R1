"""Fixed locations of the package. Nothing here reads data."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REVISION = REPO / "revision"
RESULTS = REVISION / "results"
SEEDS = (21101, 22307, 23509, 24733)


def setup_imports() -> None:
    """Make `review_controls` and the ERGT runtime importable."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import review_controls.a3_training_input  # noqa: F401  (adds the runtime to sys.path)


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()
