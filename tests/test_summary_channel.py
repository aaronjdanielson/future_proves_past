"""D-139: the season-summary channel. Records are admissible only when released by the example's cutoff, college records
only for earlier seasons, the strict control loses every international record after the first NCAA season, a summary-only
player counts as present, and a model without the channel is unchanged by the new batch keys."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from fpp.model import features as F
from fpp.model.dataset import FoldDataset, post_first_season_summary_mask


def _table():
    rows = [  # player 1: JUCO 2021, 2022; international 2019 (pre-college) and 2025 (after his first D-I season 2023)
        dict(summary_id="a", player_id=1, season=2021, level="LOWER", competition_id=-1, channel="ncaa"),
        dict(summary_id="b", player_id=1, season=2022, level="LOWER", competition_id=-1, channel="ncaa"),
        dict(summary_id="c", player_id=1, season=2019, level="INTL", competition_id=76, channel="intl"),
        dict(summary_id="d", player_id=1, season=2025, level="INTL", competition_id=76, channel="intl"),
    ]
    t = pd.DataFrame(rows)
    end = {"LOWER": "04-30", "INTL": "06-30"}
    t["period_end"] = pd.to_datetime(t["season"].astype(str) + "-" + t["level"].map(end))
    t["release_date"] = t["period_end"] + pd.Timedelta(days=1)
    for c, v in dict(GP=30, GS=20, MIN=900, PTS=450, FGM=160, FGA=360, FG3M=40, FG3A=120, FTM=90, FTA=120, TRB=180, AST=60,
                     STL=30, BLK=10, TOV=50, PF=70).items():
        t[c] = float(v)
    t["league_strength"] = np.where(t["level"] == "INTL", -1.5, np.nan)
    return t


def _stub(store, excluded=None):
    return SimpleNamespace(summaries=store, summary_excluded=excluded)


def test_store_features():
    s = F.SummaryStore.from_frame(_table())
    j = {n: i for i, n in enumerate(F.SUMMARY_RAW_FIELDS)}
    lower = int(np.flatnonzero((s.season == 2021) & (s.level == F.SUMMARY_LEVEL_CODES["LOWER"]))[0])
    intl = int(np.flatnonzero((s.season == 2019) & (s.level == F.SUMMARY_LEVEL_CODES["INTL"]))[0])
    assert np.isclose(s.raw[lower, j["pts40"]], 40 * 450 / 900) and np.isclose(s.raw[lower, j["fg3_pct"]], 40 / 120)
    assert np.isnan(s.raw[lower, j["league_strength"]]) and np.isclose(s.raw[intl, j["league_strength"]], -1.5)
    assert s.season.tolist() == sorted(s.season.tolist())          # chronological per player


def test_forward_admissibility_and_strict_control():
    s = F.SummaryStore.from_frame(_table())
    unit = SimpleNamespace(player_id=1, season=2023)
    cutoff = F._days(pd.Series([pd.Timestamp("2022-10-01")]))[0]
    intl, ncaa = FoldDataset._summary_rows(_stub(s), unit, cutoff)
    seasons = lambda r: sorted(s.season[r].tolist())        # noqa: E731
    assert seasons(ncaa) == [2021, 2022] and seasons(intl) == [2019]       # 2025 not yet released
    # forecasting his 2026 season (cutoff 2025-10-01): the 2025 international season is released and admissible ...
    late = F._days(pd.Series([pd.Timestamp("2025-10-01")]))[0]
    intl2, _ = FoldDataset._summary_rows(_stub(s), SimpleNamespace(player_id=1, season=2026), late)
    assert 2025 in s.season[intl2].tolist()
    # ... but not for the strict control, whose first NCAA season ended 2023-04-30
    units = pd.DataFrame({"player_id": [1], "period_start": [pd.Timestamp("2022-11-01")], "period_end": [pd.Timestamp("2023-04-30")],
                          "season": [2023], "first_season": [2023]})
    excl = post_first_season_summary_mask(s, units)
    intl3, ncaa3 = FoldDataset._summary_rows(_stub(s, excl), SimpleNamespace(player_id=1, season=2026), late)
    assert 2025 not in s.season[intl3].tolist() and 2019 in s.season[intl3].tolist()
    assert sorted(s.season[ncaa3].tolist()) == [2021, 2022]                 # college records never excluded


def test_channel_and_present_flag():
    s = F.SummaryStore.from_frame(_table())
    norm = F.SummaryNormalizer.fit(s, np.arange(len(s.player_id)))
    target = F._days(pd.Series([pd.Timestamp("2022-11-01")]))[0]
    ch = F.build_summary_channel(s, np.array([0, 1]), norm, target)
    assert ch.present and ch.x.shape == (2, len(F.SUMMARY_FIELDS)) and ch.mask[:, -1].all()
    assert not F.build_summary_channel(s, np.zeros(0, dtype=np.int64), norm, target).present


def test_tower_uses_summaries_only_when_enabled():
    from fpp.model.tower import ChannelPool, SummaryEncoder
    torch.manual_seed(0)
    pool, enc = ChannelPool(), SummaryEncoder()
    B, T = 2, 1
    ch = {"valid": torch.zeros(B, T, dtype=torch.bool), "weight": torch.zeros(B, T), "recency": torch.zeros(B, T),
          "season": torch.zeros(B, T, dtype=torch.long), "order": torch.zeros(B, T, dtype=torch.long),
          "evidence": torch.zeros(B, len(F.EVIDENCE_NAMES)), "present": torch.zeros(B, dtype=torch.bool)}
    e = torch.zeros(B, T, pool.width)
    s = F.SummaryStore.from_frame(_table()); norm = F.SummaryNormalizer.fit(s, np.arange(4))
    target = F._days(pd.Series([pd.Timestamp("2022-11-01")]))[0]
    sb = F._pad_summary([F.build_summary_channel(s, np.array([0, 1]), norm, target), F.SummaryChannel.empty()])
    plain = pool(e, ch)
    with_s = pool(e, ch, enc(sb))
    assert torch.allclose(plain[1], with_s[1])                     # no summaries, no games: still the empty vector
    assert torch.allclose(plain[0], pool.empty) and not torch.allclose(with_s[0], pool.empty)   # summary-only player is present
