"""D-144: provider seasons first in the international season resolver; stale ratings masked."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fpp.data.assemble import (CLUSTER_DERIVATION, PROVIDER_DERIVATION, cluster_periods, drop_stale, end_year_label,
                               resolve_intl_seasons)


def _team(rows):
    return pd.DataFrame(rows, columns=["GameID", "LeagueID", "Date", "Season"])


def test_without_provider_equals_the_old_resolver():
    dates = pd.to_datetime(["2021-10-01", "2021-11-05", "2022-03-01", "2022-10-03", "2023-02-01"])
    team = _team([(i, 7, d, 0) for i, d in enumerate(dates)])
    out, periods = resolve_intl_seasons(team, None)
    old = cluster_periods(team["Date"])
    assert set(out["season_method"]) == {"competition_period"}
    assert (periods["derivation"] == CLUSTER_DERIVATION).all()
    assert list(periods["season"]) == list(old["season"])


def test_provider_season_wins_and_splits_a_merged_bucket():
    # BSN-like: a July-November 2021 season and an April-August 2022 season (60-day gap rule would merge neither, but the
    # end-year vote labels both 2022 and the overlong guard cannot resolve them)
    d21 = pd.date_range("2021-07-10", "2021-11-17", freq="7D")
    d22 = pd.date_range("2022-04-09", "2022-08-20", freq="7D")
    rows = [(i, 62, d, 2022) for i, d in enumerate(d21)] + [(100 + i, 62, d, 2022) for i, d in enumerate(d22)]
    team = _team(rows)
    provider = pd.DataFrame({"GameID": [r[0] for r in rows], "season": [2021] * len(d21) + [2022] * len(d22),
                             "provider_season_id": [899] * len(d21) + [988] * len(d22)})
    out, periods = resolve_intl_seasons(team, provider)
    assert (out["season_method"] == "provider_identifier").all()
    assert set(out.loc[out["GameID"] < 100, "season"]) == {2021} and set(out.loc[out["GameID"] >= 100, "season"]) == {2022}
    assert set(out["provider_season_id_pv"]) == {899, 988}
    p = periods.set_index("season")
    assert p.loc[2021, "start"] == pd.Timestamp("2021-07-10") and p.loc[2022, "end"] == d22.max().normalize()
    assert (periods["guard"] == "").all() and (periods["derivation"] == PROVIDER_DERIVATION).all()


def test_unlisted_game_inside_a_provider_period_takes_it_and_others_fall_back():
    listed = pd.date_range("2022-10-01", "2023-03-01", freq="10D")
    rows = [(i, 9, d, 2023) for i, d in enumerate(listed)]
    rows += [(500, 9, pd.Timestamp("2022-12-25"), 2023)]                           # inside the provider period, unlisted
    rows += [(600, 9, pd.Timestamp("2025-01-10"), 2025), (601, 9, pd.Timestamp("2025-02-10"), 2025)]   # no provider season
    team = _team(rows)
    provider = pd.DataFrame({"GameID": list(range(len(listed))), "season": 2023, "provider_season_id": 1100})
    out, periods = resolve_intl_seasons(team, provider)
    m = out.set_index("GameID")["season_method"]
    assert m[500] == "provider_period" and out.set_index("GameID").loc[500, "season"] == 2023
    assert m[600] == "competition_period" and out.set_index("GameID").loc[600, "season"] == 2025
    assert sorted(periods["derivation"]) == sorted([PROVIDER_DERIVATION, CLUSTER_DERIVATION])
    assert not periods.duplicated(["competition_id", "season"]).any()


def test_a_fallback_cluster_with_a_provider_label_is_folded_into_that_period():
    listed = pd.date_range("2023-01-10", "2023-04-10", freq="10D")
    rows = [(i, 5, d, 2023) for i, d in enumerate(listed)] + [(900, 5, pd.Timestamp("2023-06-20"), 2023)]   # after the period
    team = _team(rows)
    provider = pd.DataFrame({"GameID": list(range(len(listed))), "season": 2023, "provider_season_id": 77})
    out, periods = resolve_intl_seasons(team, provider)
    assert out.set_index("GameID").loc[900, "season"] == 2023              # its cluster votes 2023 (before 1 August)
    assert len(periods) == 1 and periods.iloc[0]["end"] == pd.Timestamp("2023-06-20")


def test_rollover_fallback_when_no_period_contains_the_game():
    team = _team([(1, 3, pd.Timestamp("2020-09-15"), 2021)])
    out, _ = resolve_intl_seasons(team, pd.DataFrame({"GameID": [99], "season": [2020], "provider_season_id": [1]}))
    assert out.iloc[0]["season_method"] in ("competition_period", "fallback_rollover")
    assert out.iloc[0]["season"] == int(end_year_label([pd.Timestamp("2020-09-15")]).iloc[0])


def test_drop_stale_masks_only_named_league_seasons():
    ratings = pd.DataFrame({"team_id": [1, 2, 3, 4], "league_id": [82, 82, 82, 62], "season": [2023, 2024, 2025, 2023], "adj_o": [1.0, 2, 3, 4]})
    out = drop_stale(ratings, {(82, 2023), (82, 2024)}, "league_id", "season")
    assert list(out["team_id"]) == [3, 4]
    assert drop_stale(ratings, None, "league_id", "season") is ratings
    assert drop_stale(None, {(1, 1)}, "league_id", "season") is None


def test_hub_dated_games_count_as_inside_a_provider_period():
    rows = [(1, 4, pd.Timestamp("2022-10-01"), 2023), (2, 4, pd.Timestamp("2022-11-01"), 2023)]
    provider = pd.DataFrame({"GameID": [1, 2], "season": [2023, 2023], "provider_season_id": [5, 5],
                             "method": ["team_schedule_page", "date_within_season"]})
    out, _ = resolve_intl_seasons(_team(rows), provider)
    assert list(out.sort_values("GameID")["season_method"]) == ["provider_identifier", "provider_period"]
    assert set(out["season"]) == {2023}
