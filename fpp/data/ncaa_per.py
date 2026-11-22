"""NCAA PER (Hollinger uPER with per-season Division I constants), vendored from ncaa_player_prediction.

Copied verbatim on 2026-11-18 from ``~/Dropbox/ncaa_player_prediction/db/per.py`` (commit e38e6a0, file SHA-256
f9f4d92bfdf7b43566acbf650d366d0550bce858c21beb95e2193157a7f95f13): ``compute_league_constants``, ``compute_team_factors``
and ``uper_series``. The frozen per-season scale lives beside this file in ``per_constants.parquet``, copied from that
project's ``artifacts/phase1/per_constants.parquet`` (SHA-256 49ece6e988a633320198dfe21dd3b013aa1a5be5eb67daa653931b4b38d5633e).
Vendored so fpp no longer imports code or reads files from a sibling project (ecosystem rule, 2026-11-18). The formulas
are unchanged; ``scripts/derived_targets.py`` applies them to observed and forecast box scores alike.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PER_CONSTANTS = Path(__file__).with_name("per_constants.parquet")
PER_CONSTANTS_SHA256 = "49ece6e988a633320198dfe21dd3b013aa1a5be5eb67daa653931b4b38d5633e"


def per_constants() -> pd.DataFrame:
    """The frozen per-season PER constants (season, d1_pace, per_scale, vop, ...), indexed by season."""
    return pd.read_parquet(PER_CONSTANTS).set_index("season")


def compute_league_constants(elig: pd.DataFrame) -> pd.DataFrame:
    """Per-season Hollinger league constants from eligible player-season rows.

    Expects derived columns fg/fga/trb already present. Also reused by the
    m0 reliability study so half-season PERs use the same season constants.
    """
    lg = elig.groupby("season").agg(
        lg_fg=("fg", "sum"), lg_fga=("fga", "sum"),
        lg_ft=("ftm", "sum"), lg_fta=("fta", "sum"),
        lg_ast=("ast", "sum"), lg_orb=("orb", "sum"),
        lg_trb=("trb", "sum"), lg_tov=("tov", "sum"),
        lg_pf=("pf", "sum"), lg_pts=("pts", "sum"),
    )
    lg["factor"] = (2.0 / 3.0) - (0.5 * (lg["lg_ast"] / lg["lg_fg"])) / (
        2.0 * (lg["lg_fg"] / lg["lg_ft"])
    )
    lg["vop"] = lg["lg_pts"] / (
        lg["lg_fga"] - lg["lg_orb"] + lg["lg_tov"] + 0.44 * lg["lg_fta"]
    )
    lg["drbp"] = (lg["lg_trb"] - lg["lg_orb"]) / lg["lg_trb"]
    lg["ft_pf"] = lg["lg_ft"] / lg["lg_pf"]
    lg["fta_pf"] = lg["lg_fta"] / lg["lg_pf"]
    return lg


def compute_team_factors(elig: pd.DataFrame) -> pd.DataFrame:
    """Per-team-season assist share of made field goals (tm_ast_fg)."""
    tm = elig.groupby(["team_id", "season"]).agg(
        tm_ast=("ast", "sum"), tm_fg=("fg", "sum")
    )
    tm["tm_ast_fg"] = np.where(tm["tm_fg"] > 0, tm["tm_ast"] / tm["tm_fg"], np.nan)
    return tm


def uper_series(df: pd.DataFrame) -> pd.Series:
    """Hollinger uPER for rows already merged with league + team constants.

    Requires columns: box stats, fg/fga/trb, min, factor, vop, drbp,
    ft_pf, fta_pf, tm_ast_fg. Returns core/min (NaN-safe).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        core = (
            df["fg3m"]
            + (2.0 / 3.0) * df["ast"]
            + (2.0 - df["factor"] * df["tm_ast_fg"]) * df["fg"]
            + df["ftm"] * 0.5 * (1.0 + (1.0 - df["tm_ast_fg"]) + (2.0 / 3.0) * df["tm_ast_fg"])
            - df["vop"] * df["tov"]
            - df["vop"] * df["drbp"] * (df["fga"] - df["fg"])
            - df["vop"] * 0.44 * (0.44 + 0.56 * df["drbp"]) * (df["fta"] - df["ftm"])
            + df["vop"] * (1.0 - df["drbp"]) * (df["trb"] - df["orb"])
            + df["vop"] * df["drbp"] * df["orb"]
            + df["vop"] * df["stl"]
            + df["vop"] * df["drbp"] * df["blk"]
            - df["pf"] * (df["ft_pf"] - 0.44 * df["fta_pf"] * df["vop"])
        )
        return core / df["min"]
