"""Small synthetic table sets for end-to-end checks of the trainer and the reporter (review 2026-11-27).

``synthetic_tables`` builds units, games, competition periods and players for a handful of players over a few NCAA
seasons, consistent with every structural rule of the season likelihood, and ``write_synthetic_tables`` writes them with a
manifest exactly as ``fpp build-tables`` would, so ``run_arm`` and ``report_run`` read them like real tables.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fpp.data.calendar import forecast_cutoff
from fpp.data.records import BOX_FIELDS
from fpp.data.tables import write_tables

LAG = pd.Timedelta(days=1)


def _box(rng, minutes: float) -> dict:
    a2 = int(rng.integers(0, 8)); a3 = int(rng.integers(0, 5)); af = int(rng.integers(0, 4))
    return {"a2": a2, "k2": int(rng.integers(0, a2 + 1)), "a3": a3, "k3": int(rng.integers(0, a3 + 1)), "af": af,
            "kf": int(rng.integers(0, af + 1)), "orb": int(rng.integers(0, 3)), "drb": int(rng.integers(0, 4)),
            "ast": int(rng.integers(0, 3)), "stl": int(rng.integers(0, 2)), "blk": int(rng.integers(0, 2)),
            "tov": int(rng.integers(0, 3)), "pf": int(rng.integers(0, 4))} if minutes > 0 else {f: 0 for f in BOX_FIELDS}


def _game(rng, *, player, gid, date, season, source, competition, competition_id, minutes, team_is_usa=False, guard=""):
    box = _box(rng, minutes)
    date = pd.Timestamp(date)
    end = pd.Timestamp(f"{season}-06-30")
    return {"record_id": f"{source}:{gid}:{player}", "source": source, "player_id": player, "game_id": gid, "date": date,
            "release_date": date + LAG, "season": season, "competition": competition, "competition_id": competition_id,
            "competition_kind": "league" if source == "intl" else source, "country": "X" if source == "intl" else None,
            "age_group": "senior", "division": "", "team_id": 1, "opp_id": 2, "team_is_usa": team_is_usa,
            "home": float(gid % 2), "starter": bool(gid % 3 == 0), "appeared": minutes > 0, "counts_valid": True,
            "minutes": float(minutes), **box, "pts": 2 * box["k2"] + 3 * box["k3"] + box["kf"],
            "regulation_minutes": 40.0, "overtime_periods": 0.0, "overtime_certified": True, "coverage_certified": True,
            "team_pts": 70.0, "opp_pts": 66.0,
            "opp_adj_o": 105.0, "opp_adj_d": 100.0, "opp_adj_pace": 68.0, "opp_strength_available": end + LAG,
            "opp_prior_adj_o": 104.0, "opp_prior_adj_d": 101.0, "opp_prior_adj_pace": 67.0,
            "opp_prior_available": pd.Timestamp(f"{season - 1}-07-01"),
            "team_adj_o": 106.0, "team_adj_d": 99.0, "team_adj_pace": 69.0, "team_strength_available": end + LAG,
            "opp_hist_winpct": 0.5, "opp_hist_placement": 4.0, "opp_hist_available": end + LAG,
            "team_hist_winpct": 0.6, "team_hist_placement": 3.0, "team_hist_available": end + LAG,
            "opp_record_winpct": np.nan, "opp_record_margin": np.nan, "season_guard": guard}


def synthetic_tables(seasons=range(2019, 2024), n_players: int = 24, seed: int = 0, label_seasons=None) -> dict:
    """Units for ``seasons`` (NCAA end-year labels) of ``n_players`` players; ``label_seasons`` (default: all) carry
    outcomes, the others are roster rows without labels (likelihood_eligible False), as a forecast cohort is."""
    rng = np.random.default_rng(seed)
    seasons = list(seasons)
    label_seasons = set(seasons if label_seasons is None else label_seasons)
    units, games, gid = [], [], 1
    for p in range(1, n_players + 1):
        first = seasons[p % len(seasons)]                      # first NCAA season
        last = min(seasons[-1], first + int(rng.integers(0, 3)))
        intl = p % 3 != 0                                      # two thirds have an international history
        n_intl = 0
        if intl:
            for k in range(4):
                d = pd.Timestamp(f"{first - 1}-01-10") + pd.Timedelta(days=20 * k)
                games.append(_game(rng, player=p, gid=gid, date=d, season=first - 1, source="intl", competition="L1",
                                   competition_id=11, minutes=float(rng.integers(5, 30))))
                gid += 1; n_intl += 1
            # a later professional season after the last NCAA season (reconstruction windows)
            for k in range(3):
                d = pd.Timestamp(f"{last}-10-15") + pd.Timedelta(days=15 * k)
                games.append(_game(rng, player=p, gid=gid, date=d, season=last + 1, source="intl", competition="L1",
                                   competition_id=11, minutes=float(rng.integers(5, 30))))
                gid += 1
        for s in range(first, last + 1):
            start, end = pd.Timestamp(f"{s - 1}-11-08"), pd.Timestamp(f"{s}-03-10")
            sched = 30
            played = int(rng.integers(0, 6))
            rows = []
            for k in range(played):
                d = start + pd.Timedelta(days=7 * k)
                mins = float(rng.integers(1, 30))
                rows.append(_game(rng, player=p, gid=gid, date=d, season=s, source="ncaa", competition="ncaa",
                                  competition_id=1, minutes=mins))
                gid += 1
            games.extend(rows)
            totals = {f: int(sum(r[f] for r in rows)) for f in BOX_FIELDS}
            minutes = float(sum(r["minutes"] for r in rows))
            labelled = s in label_seasons
            units.append({
                "unit_id": f"{p}:{s}:1", "player_id": p, "season": s, "team_id": 1, "period_start": start, "period_end": end,
                "release_date": end + LAG, "forecast_cutoff": pd.Timestamp(forecast_cutoff(s)),
                "likelihood_eligible": labelled, "exclusion_reasons": "" if labelled else "NO_OUTCOME",
                "evidence": "SEASON_SUMMARY_RECONCILED" if labelled else None,
                "first_season": first, "first_year": s == first, "ncaa_seasons_completed": s - first,
                "intl_entrant": bool(intl and s == first), "intl_history": bool(intl), "any_pre_ncaa": bool(intl and s == first),
                "n_intl_games": n_intl, "n_national_games": 0, "n_national_nonusa_games": 0, "n_event_games": 0,
                "games_played": played, "starts": sum(bool(r["starter"]) for r in rows), "minutes": minutes,
                "points": sum(r["pts"] for r in rows), "overtime_periods": 0.0, "overtime_known": True, "scheduled_games": sched,
                **totals, "dob": pd.Timestamp(f"{first - 19}-03-01"),
                "age_at_cutoff": (pd.Timestamp(forecast_cutoff(s)) - pd.Timestamp(f"{first - 19}-03-01")).days / 365.2425,
                "height_cm": 195.0 + p % 10, "weight_kg": 90.0, "position": "G" if p % 2 else "F", "conference": "C1",
                "role": "freshman" if s == first else "returning", "class": "Fr" if s == first else "So",
                "recruit_national_rank": np.nan, "recruit_composite_score": np.nan, "recruit_star_rating": np.nan,
                "recruit_status": "not_rankable_international" if intl else "unranked_domestic",
                "nationality": "France" if intl else "United States",
                "dest_prior_adj_o": 105.0, "dest_prior_adj_d": 100.0, "dest_prior_adj_pace": 68.0, "dest_prior_games": 30.0,
            })
    units = pd.DataFrame(units)
    games = pd.DataFrame(games)
    periods = []
    for s in sorted(games.loc[games["source"] == "intl", "season"].unique()):
        periods.append({"source": "intl", "competition_id": 11, "competition": "L1", "season": int(s),
                        "start": pd.Timestamp(f"{s - 1}-09-01"), "end": pd.Timestamp(f"{s}-06-15")})
    for s in seasons:
        periods.append({"source": "ncaa", "competition_id": 1, "competition": "ncaa", "season": s,
                        "start": pd.Timestamp(f"{s - 1}-11-01"), "end": pd.Timestamp(f"{s}-04-10")})
    players = units.drop_duplicates("player_id")[["player_id", "dob"]].reset_index(drop=True)
    return {"units": units, "games": games, "competition_periods": pd.DataFrame(periods), "players": players, "audit": {}}


def write_synthetic_tables(tables: dict, out: Path) -> Path:
    write_tables(tables, Path(out), config={"synthetic": True}, fingerprints={})
    return Path(out)


def small_run_kwargs(**over) -> dict:
    """The fastest settings that exercise the whole trainer: one epoch, few quadrature nodes, a short baseline fit."""
    kw = dict(epochs=1, batch_size=64, nodes_train=8, nodes_eval=8, baseline_rows=200, baseline_iter=3, threads=1,
              quadrature_tolerance=1e-2, width=8, hidden=8, feature_schema="v10", feature_blocks=())
    kw.update(over)
    return kw
