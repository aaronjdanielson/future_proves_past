"""NCAA PER from the hub (portal_pivot_db), where PER is defined and stored (user, 2026-11-18).

The hub computes PER in ``portal_pivot.features.ncaa_per`` and stores it in ncaa.db (``per_player_seasons``,
``per_season_constants``, ``per_team_seasons``); ``apply_per`` applies the same formula and stored constants to forecast box
rows. This module is fpp's only entry to that code.

Import (portal session, 2026-11-18): the hub package is not installed into /opt/homebrew/bin/python3, so the hub repo is
appended to ``sys.path`` (appended, so the hub's own ``scripts``/``tests`` never shadow fpp's) from ``PORTAL_REPO_DIR``,
default ~/Dropbox/portal_pivot_db, the variable the hub itself uses. Importing it loads only that module, numpy and pandas.
A frozen snapshot (``scripts/snapshot_portal.sh``) also keeps a copy of the module in ``<snapshot>/code/ncaa_per.py``. Builds
read from a snapshot load that copy, so a later change to the hub's file cannot change their PER.

Version (sessions don't commit, so a git hash does not identify the code): every stored row carries
``build_id = ncaa_per-<UTC time>-<first 12 hex of the module's SHA-256>``. ``check_formula`` refuses to apply PER unless the
loaded module's ``formula_sha256()`` matches the stored build_id (and, when given, the full hash recorded with the snapshot).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd

DEFAULT_REPO = Path.home() / "Dropbox/portal_pivot_db"
MODULE_REL = Path("portal_pivot/features/ncaa_per.py")
SNAPSHOT_COPY = Path("code/ncaa_per.py")
_BUILD_ID = re.compile(r"^ncaa_per-.+-([0-9a-f]{12})$")


def hub_repo() -> Path:
    return Path(os.environ.get("PORTAL_REPO_DIR", DEFAULT_REPO)).expanduser().resolve()


def snapshot_root(db_dir: Path | str | None) -> Path | None:
    """The snapshot directory that holds ``db_dir`` (``<snapshot>/db``), if it carries a frozen copy of the module."""
    if db_dir is None:
        return None
    root = Path(db_dir).resolve().parent
    return root if (root / SNAPSHOT_COPY).is_file() else None


def hub_module(snapshot: Path | str | None = None) -> ModuleType:
    """The PER module: the snapshot's frozen copy when ``snapshot`` has one, else the live hub's."""
    if snapshot is not None and (Path(snapshot) / SNAPSHOT_COPY).is_file():
        path = (Path(snapshot) / SNAPSHOT_COPY).resolve()
        name = "fpp_hub_ncaa_per_" + hashlib.sha1(str(path).encode()).hexdigest()[:12]
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
        return mod
    repo = hub_repo()
    path = (repo / MODULE_REL).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"hub PER module not found at {path} (set PORTAL_REPO_DIR)")
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    mod = importlib.import_module("portal_pivot.features.ncaa_per")
    if Path(mod.__file__).resolve() != path:
        raise ImportError(f"portal_pivot.features.ncaa_per resolved to {mod.__file__}, not the hub's {path}")
    return mod


def formula_prefix(build_id: str) -> str:
    """The 12-hex formula hash a build_id carries."""
    m = _BUILD_ID.match(str(build_id))
    if not m:
        raise ValueError(f"not an ncaa_per build_id: {build_id!r}")
    return m.group(1)


def check_formula(mod: ModuleType, build_id: str, expected_sha256: str | None = None) -> str:
    """The module's full formula hash, after checking it built the stored rows."""
    sha = mod.formula_sha256()
    if sha[:12] != formula_prefix(build_id):
        raise RuntimeError(f"PER formula mismatch: module {sha[:12]} vs stored build {build_id}")
    if expected_sha256 is not None and sha != expected_sha256:
        raise RuntimeError(f"PER formula mismatch: module {sha} vs recorded {expected_sha256}")
    return sha


def stored_tables(stores) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(per_season_constants, per_team_seasons, build_id) from a store's ncaa.db; both tables must come from one build."""
    consts = stores.frame("roster", "SELECT * FROM per_season_constants")
    teams = stores.frame("roster", "SELECT * FROM per_team_seasons")
    ids = set(consts["build_id"]) | set(teams["build_id"])
    if len(ids) != 1:
        raise RuntimeError(f"PER tables mix builds: {sorted(ids)}")
    return consts, teams, ids.pop()


def apply(rows: pd.DataFrame, stores, expected_sha256: str | None = None) -> tuple[pd.DataFrame, dict]:
    """``apply_per`` on ``rows`` (season, team_id and the box columns) with the store's stored constants, plus provenance."""
    mod = hub_module(snapshot_root(getattr(stores, "db_dir", None)))
    consts, teams, build_id = stored_tables(stores)
    sha = check_formula(mod, build_id, expected_sha256)
    return mod.apply_per(rows, consts, teams), {"per_build_id": build_id, "per_formula_sha256": sha,
                                                "per_module": str(Path(mod.__file__).resolve())}
