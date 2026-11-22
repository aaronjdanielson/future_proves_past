"""D-146: the dated international RAPM attached per game, strictly before the game date."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fpp.data.assemble import DATED_RAPM_COLUMNS, GAME_COLUMNS, attach_dated_rapm
from fpp.model import features as F


def _games():
    return pd.DataFrame({"source": ["intl", "intl", "intl", "ncaa", "intl"], "player_id": [7, 7, 7, 7, 8],
                         "competition_id": [62, 62, 62, 0, 62],
                         "date": pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-12", "2021-01-12", "2021-01-12"])})


def _dated():
    r = pd.DataFrame({"league_id": [62, 62, 62], "player_id": [7, 7, 7], "date": ["2021-01-04", "2021-01-04", "2021-01-11"],
                      "orapm": [1.0, 1.0, 2.0], "drapm": [-0.5, -0.5, -1.0], "rapm_sd": [2.5, 2.5, 2.4], "eff_poss": [300.0, 300.0, 400.0]})
    lv = pd.DataFrame({"league_id": [62, 62], "date": ["2021-01-04", "2021-01-11"], "off_level": [0.1, 0.2], "def_level": [0.3, 0.4]})
    return r.drop_duplicates(["league_id", "player_id", "date"]), lv, "run"


def test_strictly_before_and_levels():
    g = attach_dated_rapm(_games(), _dated())
    # game on the rating's own date cannot use it (usable from D + 1)
    assert np.isnan(g.loc[0, "drapm_o"])
    # next day: the 2021-01-04 rating, one day old, with that date's levels
    assert g.loc[1, "drapm_o"] == 1.0 and g.loc[1, "drapm_age_days"] == 1 and g.loc[1, "drapm_off_level"] == 0.1
    # a week later: the 2021-01-11 rating
    assert g.loc[2, "drapm_o"] == 2.0 and g.loc[2, "drapm_sd"] == 2.4 and g.loc[2, "drapm_poss"] == 400.0 and g.loc[2, "drapm_def_level"] == 0.4


def test_non_intl_rows_and_unknown_players_stay_missing():
    g = attach_dated_rapm(_games(), _dated())
    assert g.loc[3, DATED_RAPM_COLUMNS].isna().all()          # NCAA row
    assert g.loc[4, DATED_RAPM_COLUMNS].isna().all()          # a player without ratings


def test_absent_store_leaves_columns_missing():
    g = attach_dated_rapm(_games(), None)
    assert all(c in g for c in DATED_RAPM_COLUMNS) and g[DATED_RAPM_COLUMNS].isna().all().all()


def test_columns_and_block_registered():
    assert all(c in GAME_COLUMNS for c in DATED_RAPM_COLUMNS)
    assert "intl_rapm_dated" in F.BLOCKS
    fields = {raw for _, raw, _ in F.BLOCK_GAME_FIELDS["intl_rapm_dated"]}
    assert fields == set(DATED_RAPM_COLUMNS)
    schema = F.feature_schema("v10", ["prior_league", "destination", "on3", "intl_rapm_dated"])
    assert all(name in schema.field_names for name, _, _ in F.BLOCK_GAME_FIELDS["intl_rapm_dated"])
