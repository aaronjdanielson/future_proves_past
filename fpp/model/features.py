"""Feature construction from the assembled tables (paper App. C.1).

Per game: transformed continuous fields with field masks
($\\tilde x_f = \\mathsf m_f\\{T_f(x_f)-\\mu_f\\}/(\\sigma_f+\\epsilon)$, log
transforms for skewed nonnegative counts, none for signed ratings, attempts
kept next to shooting proportions), categorical descriptors as integer
codes for 8-dimensional embeddings with an unknown entry, and the clocks
$[\\tau_g, \\operatorname{sgn}(\\tau_g)\\log(1+|\\tau_g|), \\log(1+r_g),
\\log(1+\\delta_g), \\text{season boundary}, \\text{first game}]$ computed
before any permutation. Pooling weights are $w_g = n_g + 1$.

Per example: the international channel (a forward history or a
reconstruction window), the prior-NCAA channel, evidence features
$\\mathcal E_i$ per channel, the unit's static inputs $Z_{it}$ and
$C_{jt}^{(c_t)}$, the time basis $v_{\\rm time}$ of eq. timebasis, and the
targets $(G, J, M, \\mathbf B, O, S)$.

Strength fields respect the cutoff: a rating whose availability date is
after the cutoff is replaced by the prior season's when that is available
and masked otherwise, so a reconstruction window clipped mid-season never
sees a season-final rating.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.records import BOX_FIELDS

DAY = np.timedelta64(1, "D")
YEAR_DAYS = 365.2425
EPS = 1e-6
MAX_GAMES = 256           # games kept per channel (the latest under the "latest" reader, the nearest to the target under "near"); truncation is recorded in the evidence
HALF_LIFE_YEARS = 0.5     # reference recency half-life (App. C.1); a learned value is challenger (g)
# Channel readers (D-109). "latest" is the registered reader: recency runs back from the channel's latest game, and the cap
# keeps the latest games — right for a forward history, whose latest game is the nearest to the target. "near" is the
# backward reader for reconstruction windows: recency runs forward from the earliest retained post-target game (so the
# games nearest the NCAA season weigh most in the recency mean) and the cap keeps the earliest games. The signed clock tau
# and the gap-to-target evidence keep the true target-to-source distances under both readers.
READERS = ("latest", "near")
TIME_BASIS_CENTERS = (0.25, 1.0, 2.0, 4.0)   # years, on log1p scale in the basis
TIME_BASIS_WIDTH = 0.6

# (name, source column, transform). Ratios are built from counts; masks come from NaN.
CONTINUOUS = [
    ("minutes", "minutes", "log1p"), ("regulation", "regulation_minutes", "identity"),
    *[(f, f, "log1p") for f in BOX_FIELDS], ("pts", "pts", "log1p"),
    ("p2", None, "ratio"), ("p3", None, "ratio"), ("pft", None, "ratio"),
    ("home", "home", "identity"), ("starter", "starter", "identity"),
    ("team_pts", "team_pts", "log1p"), ("opp_pts", "opp_pts", "log1p"), ("margin", None, "identity"),
    ("opp_adj_o", None, "identity"), ("opp_adj_d", None, "identity"), ("opp_adj_pace", None, "identity"),
    ("team_adj_o", None, "identity"), ("team_adj_d", None, "identity"), ("team_adj_pace", None, "identity"),
    ("opp_hist_winpct", None, "identity"), ("opp_hist_placement", None, "log1p"),
    ("team_hist_winpct", None, "identity"), ("team_hist_placement", None, "log1p"),
    ("opp_record_winpct", None, "identity"), ("opp_record_margin", None, "identity"),
    ("overtime", "overtime_periods", "identity"), ("coverage", "coverage_certified", "identity"),
    ("age_at_game", None, "identity"),
]
FIELD_NAMES = [name for name, _, _ in CONTINUOUS]
CATEGORICAL = ["competition", "competition_kind", "country", "age_group", "division", "source"]
CLOCK_NAMES = ["tau", "tau_log", "recency_log", "gap_log", "season_boundary", "first_game"]
STATIC_CONTINUOUS = ["age_at_cutoff", "ncaa_seasons_completed", "first_year", "height_cm", "weight_kg",
                     "recruit_rank_log", "recruit_composite", "recruit_stars",
                     "dest_prior_adj_o", "dest_prior_adj_d", "dest_prior_adj_pace", "dest_prior_games_log"]
STATIC_CATEGORICAL = ["position", "conference", "role", "class"]                    # feature schema v7
STATIC_CATEGORICAL_V8 = STATIC_CATEGORICAL + ["recruit_status"]                     # v8 (D-049): why a rank is missing
# v10 (D-121): the provider's class label marks a redshirt or ineligible season on the season itself, after the fact
# ("RS-Fr" with zero games is "Fr" the next season; the labels are all but absent from the current season's rosters), so
# the field carries the outcome. v10 does not read the class at all: age, NCAA seasons completed, the first-year flag
# and the role carry career stage. v7-v9 keep the field so that their saved runs reproduce.
HINDSIGHT_CATEGORICAL = ("class",)
EVIDENCE_NAMES = ["n_games_log", "minutes_log", "coverage_share", "span_years", "gap_to_target_years",
                  "n_seasons", "starter_known_share", "strength_known_share", "age_known_share", "truncated"]
TARGET_COUNTS = list(BOX_FIELDS)   # A2 K2 A3 K3 Af Kf ORB DRB AST STL BLK TOV PF — the COUNT_NAMES order
SHOT_COUNTS = ("a2", "k2", "a3", "k3", "af", "kf")   # D-141: (attempts, makes) per shot type, for the eb_shooting summary


# --------------------------------------------------------------------------- #
# Feature schemas (D-065): v7 = the registered fields, v8 = v7 + recruiting status,
# v9 = v8 + optional blocks from the sibling-model inventory (docs/SIBLING_FIELDS_2026_09_30.md)
# --------------------------------------------------------------------------- #

# (name, unit column, transform) in STATIC_CONTINUOUS order; the base static inputs of every schema.
BASE_STATIC_CONTINUOUS = [
    ("age_at_cutoff", "age_at_cutoff", "identity"), ("ncaa_seasons_completed", "ncaa_seasons_completed", "identity"),
    ("first_year", "first_year", "identity"), ("height_cm", "height_cm", "identity"), ("weight_kg", "weight_kg", "identity"),
    ("recruit_rank_log", "recruit_national_rank", "log1p"), ("recruit_composite", "recruit_composite_score", "identity"),
    ("recruit_stars", "recruit_star_rating", "identity"),
    ("dest_prior_adj_o", "dest_prior_adj_o", "identity"), ("dest_prior_adj_d", "dest_prior_adj_d", "identity"),
    ("dest_prior_adj_pace", "dest_prior_adj_pace", "identity"), ("dest_prior_games_log", "dest_prior_games", "log1p"),
]
assert [n for n, _, _ in BASE_STATIC_CONTINUOUS] == STATIC_CONTINUOUS

BLOCKS = ("prior_league", "usage", "team_shares", "destination", "intl_rapm", "on3", "hs", "hs_alumni", "league_strength", "lower_div", "ld_shooting",
          "intl_rapm_dated")
# The production model (D-100, adopted 2026-11-09 after four fold/seed pairs): `v9` without blocks, and `auto` on tables
# that carry these blocks' columns. The D-065 set added `usage` and `intl_rapm`, which cost every cohort (most of all
# first-year internationals); runs record their blocks explicitly, so saved runs keep the set they were trained with.
V9_DEFAULT_BLOCKS = ("prior_league", "destination", "on3")
AUTO_BLOCK_COLUMNS = ("prior_league", "dest_ret_min_share", "recruit_rank_from_on3")
# Per-game fields of the optional blocks (tables v11 and later carry the columns; missing columns read as masked).
BLOCK_GAME_FIELDS = {
    "usage": [("usage_game", "usage_game", "identity"), ("pts_share", "pts_share", "identity"), ("fga_share", "fga_share", "identity"),
              ("ast_share", "ast_share", "identity"), ("reb_share", "reb_share", "identity"), ("tov_share", "tov_share", "identity"),
              ("team_poss", "team_poss", "log1p"), ("min_rank_on_team", "min_rank_on_team", "log1p"),
              ("n_team_contributors", "n_team_contributors", "log1p")],
    # D-138 (tables v21): per game, the player's share of the team's minutes; for each major statistic his absolute share of
    # the team's total, and that share relative to his share of minutes (rebounds: of the rebounds available)
    "team_shares": [("min_share", "min_share", "identity")]
                   + [(f"abs_{c}", f"abs_{c}", "identity") for c in ("pts", "a2", "a3", "af", "orb", "drb", "ast", "stl", "blk", "tov", "pf")]
                   + [(f"rel_{c}", f"rel_{c}", "log1p") for c in ("pts", "a2", "a3", "af", "orb", "drb", "ast", "stl", "blk", "tov", "pf")],
    "intl_rapm": [("rapm_orapm", "rapm_orapm", "identity"), ("rapm_drapm", "rapm_drapm", "identity"),
                  ("rapm_off_equiv", "rapm_off_equiv", "log1p"), ("rapm_snapshot_age", "rapm_snapshot_age_days", "log1p")],
    # D-100 (tables v17): the game's league on the cross-league RAPM scale, −(calibration shift) of the prior season,
    # EuroLeague 0, higher = stronger; one shared scale the competition embedding cannot give rare leagues
    "league_strength": [("league_strength", "league_strength", "identity")],
    # D-146 (tables v21): the dated international RAPM, the player's latest weekly rating in the game's league dated strictly
    # before the game; league-relative ratings, the sd of their error, recency-weighted possessions, the rating's age, and the
    # league's offensive and defensive levels within its fit group
    "intl_rapm_dated": [("drapm_o", "drapm_o", "identity"), ("drapm_d", "drapm_d", "identity"), ("drapm_sd", "drapm_sd", "identity"),
                        ("drapm_poss", "drapm_poss", "log1p"), ("drapm_age", "drapm_age_days", "log1p"),
                        ("drapm_off_level", "drapm_off_level", "identity"), ("drapm_def_level", "drapm_def_level", "identity")],
}
# Static unit fields of the optional blocks.
BLOCK_STATIC_FIELDS = {
    "prior_league": [("prior_league_known", "prior_league_known", "identity")],
    "destination": [("dest_ret_min_share", "dest_ret_min_share", "identity"), ("dest_ret_pts_share", "dest_ret_pts_share", "identity"),
                    ("dest_ret_reb_share", "dest_ret_reb_share", "identity"), ("dest_ret_starts_share", "dest_ret_starts_share", "identity"),
                    ("dest_ret_players_log", "dest_ret_players", "log1p"), ("dest_ret_rapm_mean", "dest_ret_rapm_mean", "identity"),
                    ("dest_ret_orapm_mean", "dest_ret_orapm_mean", "identity"), ("dest_ret_drapm_mean", "dest_ret_drapm_mean", "identity"),
                    ("dest_ret_rapm_n_log", "dest_ret_rapm_n", "log1p"), ("dest_ret_measurable", "dest_ret_measurable", "identity"),
                    ("dest_fg3_rate", "dest_fg3_rate", "identity"), ("dest_fta_rate", "dest_fta_rate", "identity"),
                    ("dest_to_pct", "dest_to_pct", "identity"), ("dest_oreb_pct", "dest_oreb_pct", "identity"),
                    ("dest_dreb_pct", "dest_dreb_pct", "identity")],
    "intl_rapm": [("intl_rapm_orapm", "intl_rapm_orapm", "identity"), ("intl_rapm_drapm", "intl_rapm_drapm", "identity"),
                  ("intl_rapm_poss_log", "intl_rapm_poss", "log1p"), ("intl_rapm_season_gap", "intl_rapm_season_gap", "identity")],
    "on3": [("recruit_rank_from_on3", "recruit_rank_from_on3", "identity")],
    # D-091 (tables v12): high school strength from earlier alumni, adjusted for their NCAA teams' strength
    "hs": [("hs_known", "hs_known", "identity"), ("hs_talent", "hs_talent", "identity"),
           ("hs_alumni_n_log", "hs_alumni_n", "log1p"), ("hs_alumni_min_share", "hs_alumni_min_share", "identity"),
           ("hs_top2_share", "hs_top2_share", "identity")],
    # D-093: alumni outcomes only (user: "no school indicators, just measure of how previous attendees have done in the
    # ncaa"): no region category and no known-school flag; an unknown school is masked like any missing input
    "hs_alumni": [("hs_talent", "hs_talent", "identity"), ("hs_alumni_n_log", "hs_alumni_n", "log1p"),
                  ("hs_alumni_min_share", "hs_alumni_min_share", "identity"), ("hs_alumni_level", "hs_alumni_level", "identity")],
    # D-101 (tables v18): the last lower-division season (D2, D3, JUCO/NAIA/other) before a first D1 season, first-year
    # units only; no known flag (a missing line is masked)
    "lower_div": [("ld_gap", "ld_gap", "identity"), ("ld_seasons_log", "ld_seasons", "log1p"), ("ld_gp_log", "ld_gp", "log1p"),
                  ("ld_mpg", "ld_mpg", "identity"), ("ld_gs_share", "ld_gs_share", "identity"),
                  ("ld_pts40", "ld_pts40", "identity"), ("ld_trb40", "ld_trb40", "identity"), ("ld_ast40", "ld_ast40", "identity"),
                  ("ld_stlblk40", "ld_stlblk40", "identity"), ("ld_tov40", "ld_tov40", "identity"),
                  ("ld_fga40", "ld_fga40", "identity"), ("ld_fg3a_share", "ld_fg3a_share", "identity"),
                  ("ld_fta_rate", "ld_fta_rate", "identity"), ("ld_ts", "ld_ts", "identity")],
    # D-133 (tables v20): the same season's three-point and free-throw record — attempts and shrunk percentages — which the
    # lower_div block does not carry; used together with lower_div
    "ld_shooting": [("ld_fg3a_log", "ld_fg3a", "log1p"), ("ld_fg3_pct", "ld_fg3_pct", "identity"),
                    ("ld_fta_log", "ld_fta", "log1p"), ("ld_ft_pct", "ld_ft_pct", "identity")],
}
BLOCK_STATIC_CATEGORICAL = {"prior_league": ["prior_league"], "hs": ["hs_region"]}


# Target clock (review 2026-11-27, finding 5): the date the encoder measures each game's distance to the target season
# from (the clocks tau, the gap-to-target evidence, the time basis, the summaries' years before). "realized_opening" is the
# unit's period_start, the team's first played game in the box scores — known only after the fact, so a postponement
# announced after the cutoff moved historical inputs; every run before 2026-11-27 used it and records no clock.
# "nominal_opening" is ``calendar.nominal_opening(season)``, a fixed date known at every forecast cutoff; new v10 fits use it.
REALIZED_OPENING = "realized_opening"
NOMINAL_OPENING = "nominal_opening"
TARGET_CLOCKS = (REALIZED_OPENING, NOMINAL_OPENING)


@dataclass(frozen=True)
class FeatureSchema:
    name: str
    blocks: tuple
    continuous: tuple            # (name, game column or None, transform), CONTINUOUS first
    static_continuous: tuple     # (name, unit column, transform), BASE_STATIC_CONTINUOUS first
    static_categorical: tuple
    target_clock: str = REALIZED_OPENING

    @property
    def field_names(self) -> list[str]:
        return [n for n, _, _ in self.continuous]

    @property
    def static_names(self) -> list[str]:
        return [n for n, _, _ in self.static_continuous]

    def describe(self) -> dict:
        out = {"name": self.name, "blocks": list(self.blocks), "game_fields": len(self.continuous),
               "static_continuous": len(self.static_continuous), "static_categorical": list(self.static_categorical)}
        if self.target_clock != REALIZED_OPENING:      # recorded only when not the clock of every earlier run
            out["target_clock"] = self.target_clock
        return out


def feature_schema(name: str = "v7", blocks=None, target_clock: str = REALIZED_OPENING) -> FeatureSchema:
    """``v7`` and ``v8`` are fixed; ``v9`` takes the optional blocks (default: the production set ``V9_DEFAULT_BLOCKS``),
    kept in canonical order. ``target_clock`` (finding 5) defaults to the realized opening, the clock of every saved run."""
    if target_clock not in TARGET_CLOCKS:
        raise ValueError(f"Unknown target clock {target_clock!r}; known: {TARGET_CLOCKS}")
    if name in ("v7", "v8"):
        if blocks:
            raise ValueError(f"Feature schema {name} takes no blocks")
        cats = STATIC_CATEGORICAL if name == "v7" else STATIC_CATEGORICAL_V8
        chosen = ()
    elif name in ("v9", "v10"):
        wanted = tuple(V9_DEFAULT_BLOCKS) if blocks is None else tuple(blocks)
        unknown = sorted(set(wanted) - set(BLOCKS))
        if unknown:
            raise ValueError(f"Unknown feature blocks {unknown}; known: {BLOCKS}")
        chosen = tuple(b for b in BLOCKS if b in wanted)
        cats = STATIC_CATEGORICAL_V8 + [c for b in chosen for c in BLOCK_STATIC_CATEGORICAL.get(b, [])]
        if name == "v10":       # D-121: the provider's class is not read
            cats = [c for c in cats if c not in HINDSIGHT_CATEGORICAL]
    else:
        raise ValueError(f"Unknown feature schema {name!r}; known: v7, v8, v9, v10")
    continuous = tuple(CONTINUOUS) + tuple(f for b in chosen for f in BLOCK_GAME_FIELDS.get(b, []))
    static = tuple(BASE_STATIC_CONTINUOUS) + tuple(f for b in chosen for f in BLOCK_STATIC_FIELDS.get(b, []))
    return FeatureSchema(name, chosen, continuous, static, tuple(cats), target_clock)


DEFAULT_SCHEMA = feature_schema("v7")


def schema_from_config(config: dict | None, units: pd.DataFrame | None = None) -> FeatureSchema:
    """The schema a run was trained under: recorded in its config (D-065 runs) or, for earlier runs, implied by the
    tables the way the code decided then (v8 when the units carry ``recruit_status``, else v7). A record without a
    ``target_clock`` (every run before 2026-11-27) keeps the realized-opening clock it was trained with."""
    rec = (config or {}).get("feature_schema")
    if rec:
        return feature_schema(rec["name"], rec.get("blocks"), rec.get("target_clock", REALIZED_OPENING))
    return feature_schema("v8" if units is not None and "recruit_status" in units.columns else "v7")


def resolve_schema(name: str = "auto", blocks=None, units: pd.DataFrame | None = None,
                   target_clock: str | None = None) -> FeatureSchema:
    """Resolution for NEW fits (the command line, the trainer, the teacher). Saved runs never come through here: they
    restore their recorded schema with ``schema_from_config``.

    ``auto`` (review 2026-11-27, finding 1) is v10 — no provider class label, which marks a redshirt or ineligible season
    after the fact (D-121) — with ``V9_DEFAULT_BLOCKS`` when the tables carry those blocks' columns and without blocks
    otherwise. Until 2026-11-27 ``auto`` selected v9 (or v8/v7 on older tables), whose static inputs include that label;
    a replication of such a run names its schema explicitly. v10 fits date their target clocks at the nominal opening
    (finding 5); v7-v9 exist to reproduce saved runs and keep the realized-opening clock.

    ``target_clock`` (review 2026-11-30, ``fpp train --target-clock``): None keeps the rule above; a named clock overrides
    it, e.g. ``realized_opening`` with v10 or ``auto`` to replicate a v10 fit made before 2026-11-27."""
    if target_clock is not None and target_clock not in TARGET_CLOCKS:
        raise ValueError(f"Unknown target clock {target_clock!r}; known: {TARGET_CLOCKS}")
    if name == "auto":
        if blocks:
            raise ValueError("Feature blocks need --feature-schema v9 or v10")
        carried = units is not None and all(c in units.columns for c in AUTO_BLOCK_COLUMNS)
        return feature_schema("v10", V9_DEFAULT_BLOCKS if carried else (), target_clock=target_clock or NOMINAL_OPENING)
    default = NOMINAL_OPENING if name == "v10" else REALIZED_OPENING
    return feature_schema(name, blocks, target_clock=target_clock or default)


def target_date_days(unit, schema: FeatureSchema | None = None) -> float:
    """The target date (days since the epoch) the encoder measures distances from, under the schema's target clock."""
    if schema is not None and schema.target_clock == NOMINAL_OPENING:
        from ..data.calendar import nominal_opening
        return float(_days(pd.Series([pd.Timestamp(nominal_opening(int(unit.season)))]))[0])
    return float(_days(pd.Series([unit.period_start]))[0])


def _days(series) -> np.ndarray:
    return (pd.to_datetime(series).values.astype("datetime64[D]") - np.datetime64("1970-01-01", "D")) / DAY


def _transform(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "log1p":
        return np.log1p(np.maximum(values, 0.0))
    return values


# --------------------------------------------------------------------------- #
# Game store: arrays per game, indexed by player
# --------------------------------------------------------------------------- #

@dataclass
class GameStore:
    """Columnar arrays for every game row, sorted by (player, date), with a player index."""
    raw: np.ndarray                 # [N, F] float32 raw continuous fields, NaN = missing
    cats: np.ndarray                # [N, C] int32 category codes (0 = unknown)
    player_id: np.ndarray           # [N] int64
    date: np.ndarray                # [N] float64 days
    release: np.ndarray             # [N] float64 days
    season: np.ndarray              # [N] int32
    is_ncaa: np.ndarray             # [N] bool
    minutes: np.ndarray             # [N] float32 (NaN → 0 for weights)
    strength: dict                  # name -> (values [N], available_days [N]) for cutoff-dependent fields
    record_id: np.ndarray           # [N] object
    vocab: dict                     # categorical -> {value: code}
    index: dict = field(default_factory=dict)   # player_id -> (start, stop) slice into the arrays
    schema: FeatureSchema = DEFAULT_SCHEMA      # D-065: which continuous fields ``raw`` holds
    missing_fields: tuple = ()                  # schema fields whose column the tables lack (read as masked)
    usable: np.ndarray | None = None            # [N] bool, D-095 row policy; None = every row usable (legacy)
    appeared: np.ndarray | None = None          # [N] bool, the assembler's appearance flag (None: tables without it)
    counts_valid: np.ndarray | None = None      # [N] bool, the assembler's count-validity flag (None: tables without it)

    @classmethod
    def from_frame(cls, games: pd.DataFrame, dobs: pd.Series | None = None, vocab: dict | None = None,
                   schema: FeatureSchema | None = None, row_guard: bool = False) -> "GameStore":
        """``row_guard`` (D-095) applies the one row policy for uncertain competition periods to every consumer of
        the store: rows whose season period the D-028 guard could not resolve leave ``rows()`` (forward and
        forecast channels), ``eligible()`` (normalization, the pretraining pool) and, through ``player_index``,
        the reconstruction windows. The rows stay in the arrays, so vocabularies and checkpoints are unchanged;
        runs trained before D-095 record no guard and are rebuilt without it."""
        schema = schema or DEFAULT_SCHEMA
        g = games.sort_values(["player_id", "date", "record_id"]).reset_index(drop=True)
        n = len(g)
        raw = np.full((n, len(schema.continuous)), np.nan, dtype=np.float32)
        counts = g[list(BOX_FIELDS)].astype("float64")
        missing = []
        for j, (name, column, kind) in enumerate(schema.continuous):
            if column is not None:
                if column not in g.columns:
                    missing.append(name)          # tables built before the block existed: the field stays masked
                    continue
                values = pd.to_numeric(g[column], errors="coerce").astype("float64").values
            elif name == "p2":
                values = np.where(counts["a2"] > 0, counts["k2"] / counts["a2"].where(counts["a2"] > 0), np.nan)
            elif name == "p3":
                values = np.where(counts["a3"] > 0, counts["k3"] / counts["a3"].where(counts["a3"] > 0), np.nan)
            elif name == "pft":
                values = np.where(counts["af"] > 0, counts["kf"] / counts["af"].where(counts["af"] > 0), np.nan)
            elif name == "margin":
                values = (g["team_pts"] - g["opp_pts"]).astype("float64").values
            elif name == "age_at_game":
                if dobs is None:
                    values = np.full(n, np.nan)
                else:
                    dob_days = _days(g["player_id"].map(dobs))
                    values = (_days(g["date"]) - dob_days) / YEAR_DAYS
            else:
                continue   # cutoff-dependent strength fields are filled per example
            raw[:, j] = _transform(np.asarray(values, dtype="float64"), kind)
        vocab = vocab or {c: {v: i + 1 for i, v in enumerate(sorted(g[c].dropna().astype(str).unique()))} for c in CATEGORICAL}
        cats = np.zeros((n, len(CATEGORICAL)), dtype=np.int32)
        for j, c in enumerate(CATEGORICAL):
            cats[:, j] = g[c].astype(str).map(vocab[c]).fillna(0).astype(np.int32).values
        strength = {}
        for name, avail in (("opp_adj_o", "opp_strength_available"), ("opp_adj_d", "opp_strength_available"),
                            ("opp_adj_pace", "opp_strength_available"), ("team_adj_o", "team_strength_available"),
                            ("team_adj_d", "team_strength_available"), ("team_adj_pace", "team_strength_available"),
                            ("opp_hist_winpct", "opp_hist_available"), ("opp_hist_placement", "opp_hist_available"),
                            ("team_hist_winpct", "team_hist_available"), ("team_hist_placement", "team_hist_available"),
                            ("opp_record_winpct", "opp_strength_available"), ("opp_record_margin", "opp_strength_available")):
            strength[name] = (pd.to_numeric(g[name], errors="coerce").astype("float32").values, _days(g[avail]))
        for name in ("opp_adj_o", "opp_adj_d", "opp_adj_pace"):
            prior = name.replace("opp_", "opp_prior_")
            strength[prior] = (pd.to_numeric(g[prior], errors="coerce").astype("float32").values, _days(g["opp_prior_available"]))
        store = cls(raw=raw, cats=cats, player_id=g["player_id"].values.astype(np.int64), date=_days(g["date"]),
                    release=_days(g["release_date"]), season=g["season"].values.astype(np.int32),
                    is_ncaa=(g["source"] == "ncaa").values, minutes=np.nan_to_num(g["minutes"].astype("float32").values),
                    strength=strength, record_id=g["record_id"].values, vocab=vocab, schema=schema, missing_fields=tuple(missing))
        if row_guard:
            from ..data.folds import UNRESOLVED_GUARD
            guard = g["season_guard"].astype(str).values if "season_guard" in g else np.full(n, "", dtype=object)
            store.usable = guard != UNRESOLVED_GUARD
        # The assembler's flags (review 2026-11-27): the pool's next-game targets need them, since the transformed fields
        # clip a negative count to zero and say nothing about whether a listed line was an appearance. A missing flag is False.
        for name in ("appeared", "counts_valid"):
            if name in g:
                setattr(store, name, g[name].astype("boolean").fillna(False).to_numpy(dtype=bool))
        starts = np.flatnonzero(np.r_[True, store.player_id[1:] != store.player_id[:-1]])
        stops = np.r_[starts[1:], n]
        store.index = {int(store.player_id[s]): (int(s), int(e)) for s, e in zip(starts, stops)}
        return store

    def restrict_vocab(self, rows: np.ndarray) -> "GameStore":
        """A store whose category vocabularies are fitted on ``rows`` only (review 2026-11-27, finding 6): values seen
        nowhere in those rows take the unknown code 0, the codes of the others follow the same sorted order as
        ``from_frame``. The fitting rows of a fold are those released by its training cutoff from players it does not
        hold out, so a category that exists only in later or held-out rows gets no embedding slot of its own and a later
        table vintage cannot renumber the fold's categories. Every other array is shared with this store."""
        import dataclasses
        rows = np.asarray(rows, dtype=np.int64)
        cats = np.zeros_like(self.cats)
        vocab = {}
        for j, c in enumerate(CATEGORICAL):
            value_of = {int(code): value for value, code in self.vocab[c].items()}
            seen = np.unique(self.cats[rows, j]) if len(rows) else np.zeros(0, dtype=self.cats.dtype)
            vocab[c] = {v: i + 1 for i, v in enumerate(sorted(value_of[int(k)] for k in seen if int(k) in value_of))}
            remap = np.zeros(max(value_of, default=0) + 1, dtype=self.cats.dtype)
            for code, value in value_of.items():
                remap[code] = vocab[c].get(value, 0)
            cats[:, j] = remap[self.cats[:, j]]
        return dataclasses.replace(self, cats=cats, vocab=vocab)

    def rows(self, player_id: int) -> np.ndarray:
        """The player's usable rows, chronological (D-095: guarded rows are left out when the store has a row policy)."""
        s, e = self.index.get(int(player_id), (0, 0))
        r = np.arange(s, e)
        return r if self.usable is None else r[self.usable[s:e]]

    @property
    def row_guard(self) -> bool:
        return self.usable is not None

    def eligible(self) -> np.ndarray:
        """[N] bool: rows the row policy admits (all rows without one)."""
        return np.ones(len(self.player_id), dtype=bool) if self.usable is None else self.usable

    def continuous(self, rows: np.ndarray, cutoff_days: float) -> np.ndarray:
        """Raw fields for the rows with cutoff-aware strength substitution; NaN = missing."""
        x = self.raw[rows].copy()
        col = {name: j for j, name in enumerate(self.schema.field_names)}
        for name in ("opp_adj_o", "opp_adj_d", "opp_adj_pace"):
            values, avail = self.strength[name]
            prior_values, prior_avail = self.strength[name.replace("opp_", "opp_prior_")]
            current = np.where(avail[rows] <= cutoff_days, values[rows], np.nan)
            fallback = np.where(prior_avail[rows] <= cutoff_days, prior_values[rows], np.nan)
            x[:, col[name]] = np.where(np.isnan(current), fallback, current)
        for name in ("team_adj_o", "team_adj_d", "team_adj_pace", "opp_hist_winpct", "opp_hist_placement",
                     "team_hist_winpct", "team_hist_placement", "opp_record_winpct", "opp_record_margin"):
            values, avail = self.strength[name]
            kind = dict((n, k) for n, _, k in CONTINUOUS)[name]
            x[:, col[name]] = _transform(np.where(avail[rows] <= cutoff_days, values[rows], np.nan), kind)
        return x


# --------------------------------------------------------------------------- #
# Season summaries (D-139; paper sec:summary): records where no game logs cover the period
# --------------------------------------------------------------------------- #

SUMMARY_LEVEL_CODES = {"LOWER": 1, "D1": 2, "INTL": 3}
SUMMARY_RAW_FIELDS = ["log_gp", "log_min", "mpg", "gs_share", "pts40", "trb40", "ast40", "stl40", "blk40", "tov40", "pf40",
                      "fga40", "fg3a40", "fta40", "fg2_pct", "fg3_pct", "ft_pct", "fg3a_share", "league_strength"]
SUMMARY_FIELDS = SUMMARY_RAW_FIELDS + ["years_before"]          # years_before: target start minus period end, per example
MAX_SUMMARIES = 24


@dataclass
class SummaryStore:
    raw: np.ndarray            # [S, len(SUMMARY_RAW_FIELDS)] float32, NaN = missing
    level: np.ndarray          # [S] int32 code (SUMMARY_LEVEL_CODES)
    player_id: np.ndarray      # [S] int64
    season: np.ndarray         # [S] int32
    end_days: np.ndarray       # [S] float64
    release: np.ndarray        # [S] float64
    is_ncaa: np.ndarray        # [S] bool: college channel (lower division, Division I); otherwise international
    minutes: np.ndarray        # [S] float32
    index: dict = field(default_factory=dict)

    @classmethod
    def from_frame(cls, t: pd.DataFrame) -> "SummaryStore":
        t = t.sort_values(["player_id", "period_end", "summary_id"]).reset_index(drop=True)
        num = lambda c: pd.to_numeric(t[c], errors="coerce").astype("float64").to_numpy() if c in t else np.full(len(t), np.nan)   # noqa: E731
        gp, mn = num("GP"), num("MIN")
        per40 = lambda c: np.where(mn > 0, 40.0 * num(c) / np.where(mn > 0, mn, 1.0), np.nan)                                   # noqa: E731
        fga, fg3a, fgm, fg3m, fta, ftm = num("FGA"), num("FG3A"), num("FGM"), num("FG3M"), num("FTA"), num("FTM")
        pct = lambda k, a: np.where(a >= 5, k / np.where(a > 0, a, 1.0), np.nan)                                               # noqa: E731
        cols = {"log_gp": np.log1p(gp), "log_min": np.log1p(mn), "mpg": np.where(gp > 0, mn / np.where(gp > 0, gp, 1.0), np.nan),
                "gs_share": np.clip(np.where(gp > 0, num("GS") / np.where(gp > 0, gp, 1.0), np.nan), 0, 1),
                "pts40": per40("PTS"), "trb40": per40("TRB"), "ast40": per40("AST"), "stl40": per40("STL"), "blk40": per40("BLK"),
                "tov40": per40("TOV"), "pf40": per40("PF"), "fga40": per40("FGA"), "fg3a40": per40("FG3A"), "fta40": per40("FTA"),
                "fg2_pct": pct(fgm - fg3m, fga - fg3a), "fg3_pct": pct(fg3m, fg3a), "ft_pct": pct(ftm, fta),
                "fg3a_share": np.where(fga >= 5, fg3a / np.where(fga > 0, fga, 1.0), np.nan), "league_strength": num("league_strength")}
        raw = np.stack([cols[c] for c in SUMMARY_RAW_FIELDS], axis=1).astype(np.float32)
        raw[~np.isfinite(raw)] = np.nan
        s = cls(raw=raw, level=t["level"].map(SUMMARY_LEVEL_CODES).fillna(0).astype(np.int32).to_numpy(),
                player_id=t["player_id"].astype(np.int64).to_numpy(), season=t["season"].astype(np.int32).to_numpy(),
                end_days=_days(t["period_end"]), release=_days(t["release_date"]), is_ncaa=(t["channel"] == "ncaa").to_numpy(),
                minutes=np.nan_to_num(mn).astype(np.float32))
        n = len(t)
        if n:
            starts = np.flatnonzero(np.r_[True, s.player_id[1:] != s.player_id[:-1]]); stops = np.r_[starts[1:], n]
            s.index = {int(s.player_id[a]): (int(a), int(b)) for a, b in zip(starts, stops)}
        return s

    def rows(self, player_id: int) -> np.ndarray:
        a, b = self.index.get(int(player_id), (0, 0))
        return np.arange(a, b)


def _robust_moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masked moments with the review's constant-field rule (2026-11-27): (mean, scale, observed) where a field never
    observed in the fitting rows is marked unobserved (its inputs are masked wherever they appear later) and a field
    with zero spread gets a unit scale instead of the EPS denominator that turned a first-seen 1 into 10^6."""
    import warnings
    observed = ~np.isnan(x).all(axis=0) if len(x) else np.zeros(x.shape[1], dtype=bool)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-missing columns: handled through ``observed``
        mu, sigma = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    mu = np.where(observed, np.nan_to_num(mu), 0.0)
    sigma = np.where(observed & (np.nan_to_num(sigma) > EPS), np.nan_to_num(sigma), 1.0)
    return mu, sigma, observed


@dataclass
class SummaryNormalizer:
    mu: np.ndarray
    sigma: np.ndarray
    observed: np.ndarray | None = None      # [F] bool under the review's constant-field rule; None = legacy (every field)

    @classmethod
    def fit(cls, store: SummaryStore, rows: np.ndarray, robust: bool = False) -> "SummaryNormalizer":
        x = store.raw[rows] if len(rows) else np.full((1, len(SUMMARY_RAW_FIELDS)), np.nan)
        if robust:
            mu, sigma, observed = _robust_moments(x.astype(np.float64))
            return cls(mu.astype(np.float64), sigma.astype(np.float64), observed)
        with np.errstate(all="ignore"):
            mu, sigma = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        return cls(np.nan_to_num(mu).astype(np.float64), np.nan_to_num(sigma).astype(np.float64))


@dataclass
class SummaryChannel:
    x: np.ndarray          # [S, len(SUMMARY_FIELDS)] standardized, zero where masked
    mask: np.ndarray       # [S, len(SUMMARY_FIELDS)]
    level: np.ndarray      # [S] int
    weight: np.ndarray     # [S] minutes + 1
    present: bool

    @classmethod
    def empty(cls) -> "SummaryChannel":
        f = len(SUMMARY_FIELDS)
        return cls(np.zeros((0, f), np.float32), np.zeros((0, f), bool), np.zeros(0, np.int32), np.zeros(0, np.float32), False)


def build_summary_channel(store: SummaryStore | None, rows: np.ndarray, normalizer: SummaryNormalizer | None, target_days: float) -> SummaryChannel:
    """The summary records of one channel for one example; ``rows`` are already admissible (see FoldDataset)."""
    if store is None or normalizer is None or len(rows) == 0:
        return SummaryChannel.empty()
    rows = rows[-MAX_SUMMARIES:]
    raw = store.raw[rows].astype(np.float64)
    mask = ~np.isnan(raw)
    if normalizer.observed is not None:
        mask &= normalizer.observed
    z = np.where(mask, (raw - normalizer.mu) / (normalizer.sigma + EPS), 0.0)
    years = np.log1p(np.maximum(target_days - store.end_days[rows], 0.0) / YEAR_DAYS)
    x = np.concatenate([z, years[:, None]], axis=1).astype(np.float32)
    m = np.concatenate([mask, np.ones((len(rows), 1), bool)], axis=1)
    return SummaryChannel(x, m, store.level[rows], (store.minutes[rows] + 1.0).astype(np.float32), True)


# --------------------------------------------------------------------------- #
# Fold-specific normalization
# --------------------------------------------------------------------------- #

@dataclass
class Normalizer:
    """Masked means and standard deviations fitted on one fold's training games.

    ``robust`` fits (review 2026-11-27) also keep which fields the fitting rows observed at all: a field never observed
    is masked wherever it appears later, and a constant field gets a unit scale. Legacy fits (``observed`` None, every
    run before 2026-11-27) keep the EPS denominator so their inputs are reproduced exactly."""
    mu: np.ndarray
    sigma: np.ndarray
    static_mu: np.ndarray
    static_sigma: np.ndarray
    observed: np.ndarray | None = None          # [F] bool, robust fits only
    static_observed: np.ndarray | None = None   # [S] bool, robust fits only

    @classmethod
    def fit(cls, store: GameStore, rows: np.ndarray, cutoff_days: float, static: np.ndarray, robust: bool = False) -> "Normalizer":
        x = store.continuous(rows, cutoff_days)
        if robust:
            mu, sigma, observed = _robust_moments(np.asarray(x, dtype=np.float64))
            s_mu, s_sigma, s_observed = _robust_moments(np.asarray(static, dtype=np.float64))
            return cls(mu.astype(np.float32), sigma.astype(np.float32), s_mu, s_sigma, observed, s_observed)
        mu = np.nanmean(x, axis=0)
        sigma = np.nanstd(x, axis=0)
        s_mu, s_sigma = np.nanmean(static, axis=0), np.nanstd(static, axis=0)
        return cls(np.nan_to_num(mu), np.nan_to_num(sigma), np.nan_to_num(s_mu), np.nan_to_num(s_sigma))

    def games(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = ~np.isnan(x)
        if self.observed is not None:
            mask &= self.observed
        z = np.where(mask, (x - self.mu) / (self.sigma + EPS), 0.0)
        return z.astype(np.float32), mask

    def static(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = ~np.isnan(s)
        if self.static_observed is not None:
            mask &= self.static_observed
        z = np.where(mask, (s - self.static_mu) / (self.static_sigma + EPS), 0.0)
        return z.astype(np.float32), mask


# --------------------------------------------------------------------------- #
# Static inputs per unit
# --------------------------------------------------------------------------- #

def static_continuous(units: pd.DataFrame, schema: FeatureSchema | None = None) -> np.ndarray:
    """Raw $Z_{it}$ and $C_{jt}^{(c_t)}$ fields in the schema's static order; NaN = missing.

    The realized schedule length S is a likelihood condition (labeled scenario), never an input: the encoder sees the
    destination's prior-season game count, known at the cutoff. A unit column the tables lack stays masked."""
    schema = schema or DEFAULT_SCHEMA
    out = np.full((len(units), len(schema.static_continuous)), np.nan)
    for j, (name, column, kind) in enumerate(schema.static_continuous):
        if column not in units.columns:
            continue
        values = pd.to_numeric(units[column], errors="coerce").astype("float64").to_numpy()
        out[:, j] = _transform(values, kind)
    return out


def static_categorical_columns(units: pd.DataFrame, schema: FeatureSchema | None = None) -> list[str]:
    """The static categoricals of the run's feature schema. Without an explicit schema (runs before D-065) the tables
    decide: v8 tables carry `recruit_status`, v7 tables do not, so v7 checkpoints keep their four static embeddings."""
    if schema is not None:
        return list(schema.static_categorical)
    return STATIC_CATEGORICAL_V8 if "recruit_status" in units.columns else STATIC_CATEGORICAL


def static_vocab(units: pd.DataFrame, schema: FeatureSchema | None = None) -> dict:
    cols = static_categorical_columns(units, schema)
    return {c: ({v: i + 1 for i, v in enumerate(sorted(units[c].dropna().astype(str).unique()))} if c in units.columns else {})
            for c in cols}


def player_dobs(tables: dict) -> pd.Series:
    """Date of birth per player for age at each game date (D-050): the units' bios, completed by the players table
    when the tables carry one (v8), so players without an NCAA unit still get ages on their game rows."""
    units = tables["units"]
    dobs = pd.to_datetime(units.drop_duplicates("player_id").set_index("player_id")["dob"], errors="coerce")
    if "players" in tables:
        extra = tables["players"].drop_duplicates("player_id").set_index("player_id")["dob"]
        dobs = dobs.combine_first(pd.to_datetime(extra, errors="coerce"))
    return dobs


def static_codes(units: pd.DataFrame, vocab: dict) -> np.ndarray:
    out = np.zeros((len(units), len(vocab)), dtype=np.int32)
    for j, c in enumerate(vocab):
        if c in units.columns:
            out[:, j] = units[c].astype(str).map(vocab[c]).fillna(0).astype(np.int32).values
    return out


def time_basis(delta_years: float, source_age: float, target_age: float) -> tuple[np.ndarray, np.ndarray]:
    """$v_{\\rm time}$ of eq. timebasis with Gaussian bumps on $\\log(1+|\\Delta|)$, gated by sign."""
    k = len(TIME_BASIS_CENTERS)
    v = np.zeros(3 + 2 * k, dtype=np.float32)
    m = np.zeros(3 + 2 * k, dtype=bool)
    if not np.isnan(source_age):
        v[0], m[0] = source_age, True
    if not np.isnan(target_age):
        v[1], m[1] = target_age, True
    if not np.isnan(delta_years):
        a = abs(delta_years)
        v[2], m[2] = a, True
        bumps = np.exp(-0.5 * ((np.log1p(a) - np.log1p(np.array(TIME_BASIS_CENTERS))) / TIME_BASIS_WIDTH) ** 2)
        if delta_years < 0:
            v[3:3 + k], m[3:3 + k] = bumps, True
        elif delta_years > 0:
            v[3 + k:], m[3 + k:] = bumps, True
    return v, m


# --------------------------------------------------------------------------- #
# Examples
# --------------------------------------------------------------------------- #

@dataclass
class Channel:
    x: np.ndarray          # [T, F] standardized, zero where masked
    mask: np.ndarray       # [T, F] field masks
    cats: np.ndarray       # [T, C] category codes
    clocks: np.ndarray     # [T, 6]
    weight: np.ndarray     # [T] pooling weight n_g + 1
    recency: np.ndarray    # [T] years from the reader's anchor: back from the latest game ("latest"), forward from the earliest ("near")
    season: np.ndarray     # [T] season labels (for contrasts)
    order: np.ndarray      # [T] chronological rank within the channel
    evidence: np.ndarray   # [10]
    present: bool
    anchor_days: float = np.nan   # the reader's anchor date (days) among the retained rows; source age and gap are measured there
    shots: np.ndarray | None = None   # D-141: [T, 6] per-game counts a2, k2, a3, k3, af, kf (NaN = unknown) for the eb_shooting summary

    @classmethod
    def empty(cls, n_fields: int) -> "Channel":
        z = np.zeros((0, n_fields), dtype=np.float32)
        return cls(z, np.zeros((0, n_fields), dtype=bool), np.zeros((0, len(CATEGORICAL)), dtype=np.int32),
                   np.zeros((0, len(CLOCK_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.float32),
                   np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
                   np.zeros(len(EVIDENCE_NAMES), dtype=np.float32), False, shots=np.zeros((0, len(SHOT_COUNTS)), dtype=np.float32))


def build_channel(store: GameStore, rows: np.ndarray, *, cutoff_days: float, target_days: float,
                  normalizer: Normalizer, reader: str = "latest") -> Channel:
    """Encode one game channel; rows are already chronological (store order). ``reader`` (D-109) selects which games the cap
    keeps and where recency is anchored: "latest" (registered) or "near" (backward windows; see READERS)."""
    if reader not in READERS:
        raise ValueError(f"reader must be one of {READERS}")
    names = store.schema.field_names
    if len(rows) == 0:
        return Channel.empty(len(names))
    truncated = len(rows) > MAX_GAMES
    if truncated:
        rows = rows[-MAX_GAMES:] if reader == "latest" else rows[:MAX_GAMES]
    raw = store.continuous(rows, cutoff_days)
    x, mask = normalizer.games(raw)
    dates = store.date[rows]
    anchor = dates.max() if reader == "latest" else dates.min()
    tau = (dates - target_days) / YEAR_DAYS
    recency = (anchor - dates) / YEAR_DAYS if reader == "latest" else (dates - anchor) / YEAR_DAYS
    gaps = np.r_[np.nan, np.diff(dates)] / YEAR_DAYS
    seasons = store.season[rows]
    boundary = np.r_[True, seasons[1:] != seasons[:-1]]
    clocks = np.stack([tau, np.sign(tau) * np.log1p(np.abs(tau)), np.log1p(recency),
                       np.log1p(np.nan_to_num(gaps)), boundary.astype(float), np.r_[1.0, np.zeros(len(rows) - 1)]], axis=1)
    minutes = store.minutes[rows]
    col = {name: j for j, name in enumerate(names)}
    span = (dates.max() - dates.min()) / YEAR_DAYS
    evidence = np.array([
        np.log1p(len(rows)), np.log1p(float(minutes.sum())), float(np.nan_to_num(raw[:, col["coverage"]]).mean()),
        span, (target_days - anchor) / YEAR_DAYS, float(len(np.unique(seasons))),
        float(mask[:, col["starter"]].mean()), float(mask[:, col["opp_adj_o"]].mean()),
        float(mask[:, col["age_at_game"]].mean()), float(truncated)], dtype=np.float32)
    # D-141: the shot counts of the same retained rows, recovered from their log1p fields (NaN stays unknown)
    shots = np.rint(np.expm1(raw[:, [col[c] for c in SHOT_COUNTS]].astype(np.float64))).astype(np.float32)
    return Channel(x, mask, store.cats[rows], clocks.astype(np.float32), (minutes + 1.0).astype(np.float32),
                   recency.astype(np.float32), seasons.astype(np.int32), np.arange(len(rows), dtype=np.int32), evidence, True,
                   float(anchor), shots)


@dataclass
class Example:
    unit_id: str
    direction: str                  # "-" forward, "+" reconstruction
    k: tuple
    intl: Channel
    ncaa: Channel
    static: np.ndarray
    static_mask: np.ndarray
    static_cats: np.ndarray
    time: np.ndarray
    time_mask: np.ndarray
    targets: dict
    weight: float = 1.0
    intl_sum: "SummaryChannel | None" = None     # D-139: season summaries of the international channel
    ncaa_sum: "SummaryChannel | None" = None     # D-139: season summaries of the college channel


def build_example(unit, *, store: GameStore, normalizer: Normalizer, static, static_mask, static_cats,
                  intl_rows: np.ndarray, ncaa_rows: np.ndarray, cutoff_days: float, direction: str,
                  k=(), weight: float = 1.0, ncaa_cutoff_days: float | None = None, reader: str = "latest",
                  summary_store: "SummaryStore | None" = None, summary_normalizer: "SummaryNormalizer | None" = None,
                  intl_summary_rows: np.ndarray | None = None, ncaa_summary_rows: np.ndarray | None = None) -> Example:
    """``cutoff_days`` dates the source channel's context; ``ncaa_cutoff_days`` (default: the same) dates the prior-NCAA
    channel's. A reconstruction example passes the target's forecast cutoff there, so its prior-NCAA context stays
    frozen at the target forecast date, identical to the forward example of the same unit (D-095). ``reader`` applies to
    the source channel only (D-109); the source anchor for the time basis is the channel's own anchor, so a truncated
    channel never dates its age and gap at a game the encoder does not see. The target date follows the store schema's
    target clock (finding 5): the realized first game for saved runs, the nominal opening for new v10 fits."""
    target_days = target_date_days(unit, store.schema)
    intl = build_channel(store, intl_rows, cutoff_days=cutoff_days, target_days=target_days, normalizer=normalizer, reader=reader)
    ncaa = build_channel(store, ncaa_rows, cutoff_days=cutoff_days if ncaa_cutoff_days is None else ncaa_cutoff_days,
                         target_days=target_days, normalizer=normalizer)
    dob = unit.dob if isinstance(unit.dob, pd.Timestamp) and not pd.isna(unit.dob) else None
    target_age = float(unit.age_at_cutoff) if not pd.isna(unit.age_at_cutoff) else np.nan
    if intl.present:
        anchor = float(intl.anchor_days)
        delta = (anchor - target_days) / YEAR_DAYS
        source_age = (anchor - float(_days(pd.Series([dob]))[0])) / YEAR_DAYS if dob is not None else np.nan
    else:
        delta, source_age = np.nan, np.nan
    t_v, t_m = time_basis(delta, source_age, target_age)
    minutes = float(unit.minutes)
    targets = {
        "games": int(unit.games_played), "starts": int(unit.starts),
        "minutes": float(np.round(minutes)),      # provider minutes are integers per game; rare fractional rows are rounded
        "counts": np.array([int(getattr(unit, c)) for c in TARGET_COUNTS], dtype=np.int64),
        "overtime": float(unit.overtime_periods), "overtime_known": bool(unit.overtime_known),
        "schedule": int(unit.scheduled_games),
    }
    empty = np.zeros(0, dtype=np.int64)
    intl_sum = build_summary_channel(summary_store, empty if intl_summary_rows is None else intl_summary_rows, summary_normalizer, target_days)
    ncaa_sum = build_summary_channel(summary_store, empty if ncaa_summary_rows is None else ncaa_summary_rows, summary_normalizer, target_days)
    return Example(unit.unit_id, direction, tuple(k), intl, ncaa, static, static_mask, static_cats, t_v, t_m, targets, weight, intl_sum, ncaa_sum)


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #

def _pad_channel(channels: list[Channel]):
    import torch
    B = len(channels)
    T = max((len(c.weight) for c in channels), default=0)
    T = max(T, 1)
    F = max((c.x.shape[1] for c in channels), default=len(FIELD_NAMES))   # the channels' schema width (D-065)
    C, K = len(CATEGORICAL), len(CLOCK_NAMES)
    x = torch.zeros(B, T, F); m = torch.zeros(B, T, F, dtype=torch.bool); cats = torch.zeros(B, T, C, dtype=torch.long)
    clocks = torch.zeros(B, T, K); w = torch.zeros(B, T); rec = torch.zeros(B, T); valid = torch.zeros(B, T, dtype=torch.bool)
    season = torch.zeros(B, T, dtype=torch.long); order = torch.zeros(B, T, dtype=torch.long)
    evidence = torch.zeros(B, len(EVIDENCE_NAMES)); present = torch.zeros(B, dtype=torch.bool)
    S = len(SHOT_COUNTS) // 2
    shots = torch.zeros(B, T, 2 * S); shots_known = torch.zeros(B, T, S, dtype=torch.bool)      # D-141
    for i, c in enumerate(channels):
        n = len(c.weight)
        if n:
            x[i, :n] = torch.from_numpy(c.x); m[i, :n] = torch.from_numpy(c.mask); cats[i, :n] = torch.from_numpy(c.cats.astype(np.int64))
            clocks[i, :n] = torch.from_numpy(c.clocks); w[i, :n] = torch.from_numpy(c.weight); rec[i, :n] = torch.from_numpy(c.recency)
            season[i, :n] = torch.from_numpy(c.season.astype(np.int64)); order[i, :n] = torch.from_numpy(c.order.astype(np.int64))
            valid[i, :n] = True
            if c.shots is not None and len(c.shots) == n:
                known = ~np.isnan(c.shots[:, 0::2]) & ~np.isnan(c.shots[:, 1::2])
                shots[i, :n] = torch.from_numpy(np.nan_to_num(c.shots).astype(np.float32)); shots_known[i, :n] = torch.from_numpy(known)
        evidence[i] = torch.from_numpy(c.evidence); present[i] = c.present
    return {"x": x, "mask": m, "cats": cats, "clocks": clocks, "weight": w, "recency": rec, "valid": valid,
            "season": season, "order": order, "evidence": evidence, "present": present, "shots": shots, "shots_known": shots_known}


def _pad_summary(channels: list) -> dict:
    import torch
    channels = [c if c is not None else SummaryChannel.empty() for c in channels]
    B, F = len(channels), len(SUMMARY_FIELDS)
    S = max(1, max((len(c.weight) for c in channels), default=0))
    x = torch.zeros(B, S, F); m = torch.zeros(B, S, F, dtype=torch.bool); level = torch.zeros(B, S, dtype=torch.long)
    w = torch.zeros(B, S); valid = torch.zeros(B, S, dtype=torch.bool); present = torch.zeros(B, dtype=torch.bool)
    for i, c in enumerate(channels):
        n = len(c.weight)
        if n:
            x[i, :n] = torch.from_numpy(c.x); m[i, :n] = torch.from_numpy(c.mask); level[i, :n] = torch.from_numpy(c.level.astype(np.int64))
            w[i, :n] = torch.from_numpy(c.weight); valid[i, :n] = True
        present[i] = bool(c.present)
    return {"x": x, "mask": m, "level": level, "weight": w, "valid": valid, "present": present}


def collate(examples: list[Example]) -> dict:
    import torch
    batch = {
        "intl_sum": _pad_summary([e.intl_sum for e in examples]),     # D-139 (empty unless the dataset holds summaries)
        "ncaa_sum": _pad_summary([e.ncaa_sum for e in examples]),
        "intl": _pad_channel([e.intl for e in examples]),
        "ncaa": _pad_channel([e.ncaa for e in examples]),
        "static": torch.from_numpy(np.stack([e.static for e in examples])),
        "static_mask": torch.from_numpy(np.stack([e.static_mask for e in examples])),
        "static_cats": torch.from_numpy(np.stack([e.static_cats for e in examples]).astype(np.int64)),
        "time": torch.from_numpy(np.stack([e.time for e in examples])),
        "time_mask": torch.from_numpy(np.stack([e.time_mask for e in examples])),
        "direction": torch.tensor([1.0 if e.direction == "+" else -1.0 for e in examples]),
        "weight": torch.tensor([e.weight for e in examples], dtype=torch.float64),
        "games": torch.tensor([e.targets["games"] for e in examples], dtype=torch.long),
        "starts": torch.tensor([e.targets["starts"] for e in examples], dtype=torch.long),
        "minutes": torch.tensor([e.targets["minutes"] for e in examples], dtype=torch.float64),
        "counts": torch.from_numpy(np.stack([e.targets["counts"] for e in examples])),
        "overtime": torch.tensor([e.targets["overtime"] for e in examples], dtype=torch.float64),
        "overtime_known": torch.tensor([e.targets["overtime_known"] for e in examples], dtype=torch.bool),
        "schedule": torch.tensor([e.targets["schedule"] for e in examples], dtype=torch.long),
        # D-070 auxiliary target: the player's standardized later professional production (NaN/False when unknown).
        "future": torch.tensor([float(e.targets.get("future", float("nan"))) for e in examples], dtype=torch.float32),
        "future_known": torch.tensor([bool(e.targets.get("future_known", False)) for e in examples], dtype=torch.bool),
        "unit_id": [e.unit_id for e in examples],
    }
    return batch


def drop_history(example: Example, p: float, rng: np.random.Generator) -> Example:
    """Training augmentation (D-097): with probability ``p`` a forward example's whole international/national history
    is removed, so the example reaches the model exactly as a player with no tracked history would (empty channel, and
    the source-age and gap-to-target parts of the time basis unobserved; the target age stays). Reconstruction examples
    and examples without a history are returned unchanged. ``drop_games`` keeps at least one game and cannot do this."""
    if p <= 0 or example.direction != "-" or not example.intl.present or rng.random() >= p:
        return example
    time, time_mask = example.time.copy(), example.time_mask.copy()
    keep = np.zeros_like(time_mask)
    keep[1] = True                                         # target age is known without any history
    time, time_mask = np.where(keep, time, 0.0).astype(time.dtype), time_mask & keep
    return Example(example.unit_id, example.direction, example.k, Channel.empty(example.intl.x.shape[1]), example.ncaa,
                   example.static, example.static_mask, example.static_cats, time, time_mask, example.targets, example.weight,
                   None, example.ncaa_sum)                       # the international summaries go with the international history


def drop_games(example: Example, p: float, rng: np.random.Generator) -> Example:
    """Training augmentation (D-070): each game of each channel is dropped with probability ``p`` (at least one row is
    kept), the game-count and minutes evidence are recomputed and the first-game flag moves to the first kept row. The
    clocks, recency, season labels and chronological ranks of the kept rows are unchanged."""
    if p <= 0:
        return example

    def thin(ch: Channel) -> Channel:
        n = len(ch.weight)
        if n <= 1:
            return ch
        keep = rng.random(n) >= p
        if not keep.any():
            keep[rng.integers(n)] = True
        rows = np.flatnonzero(keep)
        clocks = ch.clocks[rows].copy()
        clocks[:, 5] = 0.0
        clocks[0, 5] = 1.0
        evidence = ch.evidence.copy()
        minutes = ch.weight[rows] - 1.0
        evidence[0] = np.log1p(len(rows))
        evidence[1] = np.log1p(float(np.maximum(minutes, 0.0).sum()))
        return Channel(ch.x[rows], ch.mask[rows], ch.cats[rows], clocks, ch.weight[rows], ch.recency[rows], ch.season[rows], ch.order[rows],
                       evidence.astype(np.float32), ch.present, shots=None if ch.shots is None else ch.shots[rows])

    return Example(example.unit_id, example.direction, example.k, thin(example.intl), thin(example.ncaa), example.static, example.static_mask,
                   example.static_cats, example.time, example.time_mask, example.targets, example.weight, example.intl_sum, example.ncaa_sum)
