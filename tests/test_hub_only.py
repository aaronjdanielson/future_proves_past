"""Ecosystem rule of 2026-11-18: fpp reads portal_pivot_db (or a frozen copy), never a sibling project's live databases."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from fpp.data.ncaa_per import PER_CONSTANTS, PER_CONSTANTS_SHA256, per_constants
from fpp.data.portal_stores import ROUTE, route, upstream_for
from fpp.data.stores import DEFAULT_PATHS, FROZEN_STORES, LIVE_SIBLING_ROOTS, Stores, refuse_live_sibling


def test_default_paths_are_frozen_copies():
    for name, path in DEFAULT_PATHS.items():
        assert Path(path).parent == FROZEN_STORES, name


@pytest.mark.parametrize("root", LIVE_SIBLING_ROOTS)
def test_sibling_paths_refused(root):
    with pytest.raises(PermissionError):
        refuse_live_sibling(root / "some.db")
    with pytest.raises(PermissionError):
        Stores({"intl": root / "intl.db"})


def test_local_copy_accepted(tmp_path):
    db = tmp_path / "intl.db"
    sqlite3.connect(db).close()
    assert refuse_live_sibling(db) == db.resolve()
    Stores({"intl": db}).close()


def test_teams_route_to_directory():
    assert route("roster", "teams") == ("ncaa", "team_directory")
    assert ROUTE[("roster", "players")] == ("ncaa", "player_directory")


def test_upstream_for_legacy_build_uses_frozen_copies(monkeypatch):
    seen = {}
    monkeypatch.setattr(Stores, "__post_init__", lambda self: seen.setdefault("paths", dict(self.paths)))
    up = upstream_for({"payload": {"config": {"source": "stores"}, "upstream": {}}})
    assert type(up) is Stores and all(Path(p).parent == FROZEN_STORES for p in seen["paths"].values())


def test_upstream_for_portal_build_uses_its_db_dir(tmp_path):
    for name in ("ncaa", "intl", "national", "prep", "transfers", "models"):
        sqlite3.connect(tmp_path / f"{name}.db").close()
    up = upstream_for({"payload": {"config": {"source": "portal"}, "upstream": {"source": {"kind": "portal_pivot_db", "db_dir": str(tmp_path)}}}})
    assert up.db_dir == tmp_path


def test_vendored_per_constants_digest():
    assert hashlib.sha256(PER_CONSTANTS.read_bytes()).hexdigest() == PER_CONSTANTS_SHA256
    pc = per_constants()
    assert {"per_scale", "vop", "d1_pace"} <= set(pc.columns) and 2026 in pc.index


def test_cli_rejects_stores_mapping_with_portal_default(tmp_path):
    from fpp import cli
    mapping = tmp_path / "stores.json"
    mapping.write_text("{}")
    with pytest.raises(SystemExit):
        cli.main(["build-tables", "--out", str(tmp_path / "t"), "--stores", str(mapping)])
