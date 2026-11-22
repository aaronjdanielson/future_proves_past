"""PER from the hub (fpp/data/hub_per.py): import convention, snapshot copy, and the formula check against build_id."""
from __future__ import annotations

import inspect
import shutil
import sqlite3

import numpy as np
import pandas as pd
import pytest

from fpp.data import hub_per, ncaa_per
from fpp.data.portal_stores import PortalStores

LIVE = hub_per.hub_repo() / hub_per.MODULE_REL
needs_hub = pytest.mark.skipif(not LIVE.is_file(), reason="hub repo not present")


def test_build_id_prefix():
    assert hub_per.formula_prefix("ncaa_per-20261118T230000Z-9b4c42fc6cb7") == "9b4c42fc6cb7"
    for bad in ("ncaa_per-9b4c42fc6cb7", "per-2026-9b4c42fc6cb7", "ncaa_per-2026-9B4C42FC6CB7", "ncaa_per-2026-9b4c42"):
        with pytest.raises(ValueError):
            hub_per.formula_prefix(bad)


@needs_hub
def test_live_import_is_the_hub_and_does_not_shadow():
    import sys
    mod = hub_per.hub_module()
    assert mod.__file__ and str(LIVE.resolve()) == str(type(LIVE)(mod.__file__).resolve())
    assert sys.path.index(str(hub_per.hub_repo())) > 0          # appended, never ahead of fpp
    for name in ("compute_league_constants", "compute_team_factors", "uper_series"):   # the legacy copy matches
        assert inspect.getsource(getattr(mod, name)) == inspect.getsource(getattr(ncaa_per, name))


def _box(rng, n_players=60, seasons=(2024, 2025), teams=6):
    rows = []
    for s in seasons:
        for p in range(n_players):
            gp = int(rng.integers(5, 34)); mins = float(gp * rng.uniform(5, 34))
            fg2a, fg3a, fta = (int(rng.integers(5, 300)) for _ in range(3))
            fg2m, fg3m, ftm = int(fg2a * rng.uniform(.35, .6)), int(fg3a * rng.uniform(.2, .45)), int(fta * rng.uniform(.5, .9))
            orb, drb = int(rng.integers(0, 80)), int(rng.integers(5, 200))
            rows.append(dict(player_id=f"p{p}", season=s, team_id=f"t{p % teams}", gp=gp, gs=None, min=mins, fg2m=fg2m,
                             fg2a=fg2a, fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta, orb=orb, drb=drb, trb=orb + drb,
                             ast=int(rng.integers(0, 150)), stl=int(rng.integers(0, 50)), blk=int(rng.integers(0, 40)),
                             tov=int(rng.integers(1, 90)), pf=int(rng.integers(5, 90)), pts=2 * fg2m + 3 * fg3m + ftm))
    box = pd.DataFrame(rows)
    pace = pd.DataFrame([dict(team_id=f"t{t}", season=s, adj_pace=float(rng.uniform(62, 74))) for s in seasons for t in range(teams - 1)])
    return box, pace                                             # last team has no pace: exercises the fallback


def _snapshot(tmp_path, consts, teams):
    (tmp_path / "db").mkdir()
    for name in ("intl", "national", "prep", "transfers", "models"):
        sqlite3.connect(tmp_path / "db" / f"{name}.db").close()
    con = sqlite3.connect(tmp_path / "db" / "ncaa.db")
    consts.to_sql("per_season_constants", con, index=False)
    teams.to_sql("per_team_seasons", con, index=False)
    con.close()
    (tmp_path / "code").mkdir()
    shutil.copy2(LIVE, tmp_path / "code" / "ncaa_per.py")
    return PortalStores(db_dir=tmp_path / "db")


@needs_hub
def test_apply_from_snapshot_reproduces_the_build(tmp_path):
    live = hub_per.hub_module()
    sha = live.formula_sha256()
    box, pace = _box(np.random.default_rng(0))
    out, consts, teams = live.build_per(box, pace, f"ncaa_per-20261118T000000Z-{sha[:12]}")
    stores = _snapshot(tmp_path, consts, teams)
    assert hub_per.snapshot_root(stores.db_dir) == tmp_path.resolve()
    got, prov = hub_per.apply(box, stores, expected_sha256=sha)
    assert prov["per_formula_sha256"] == sha and prov["per_module"].endswith("code/ncaa_per.py")
    np.testing.assert_allclose(got["per"].to_numpy(float), out["per"].to_numpy(float), rtol=1e-12, equal_nan=True)
    assert np.nanmean(got["per"]) > 0
    stores.close()


@needs_hub
def test_formula_mismatch_refused(tmp_path):
    live = hub_per.hub_module()
    box, pace = _box(np.random.default_rng(1))
    _, consts, teams = live.build_per(box, pace, "ncaa_per-20261118T000000Z-000000000000")
    stores = _snapshot(tmp_path, consts, teams)
    with pytest.raises(RuntimeError, match="formula mismatch"):
        hub_per.apply(box, stores)
    with pytest.raises(RuntimeError, match="formula mismatch"):
        hub_per.check_formula(live, f"ncaa_per-x-{live.formula_sha256()[:12]}", expected_sha256="0" * 64)
    stores.close()


@needs_hub
def test_mixed_builds_refused(tmp_path):
    live = hub_per.hub_module()
    sha12 = live.formula_sha256()[:12]
    box, pace = _box(np.random.default_rng(2))
    _, consts, teams = live.build_per(box, pace, f"ncaa_per-20261118T000000Z-{sha12}")
    teams["build_id"] = f"ncaa_per-20261119T000000Z-{sha12}"
    stores = _snapshot(tmp_path, consts, teams)
    with pytest.raises(RuntimeError, match="mix builds"):
        hub_per.apply(box, stores)
    stores.close()
