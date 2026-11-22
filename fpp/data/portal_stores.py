"""portal_pivot_db as the source of truth (D-135): the same reads as ``Stores``, routed to the portal's databases.

``Stores`` reads the upstream stores of each sibling project (roster.db, kenpom's intl/national DBs, events.db, the RAPM
DBs). The portal consolidates them (``~/Dropbox/portal_pivot_db/db``; its docs/RUNBOOK.md section 4 maps every consumer
table). ``PortalStores`` keeps every query of ``Stores`` unchanged and routes each (logical store, table) to the portal
database and table that hold it. Point it at the live portal or, for a reproducible build, at a frozen copy of the portal's
``db`` directory (``cache/snapshots/portal_<date>``). Read-only: connections open with ``mode=ro`` and ``query_only``.

Routing (verified 2026-11-17 against cache/snapshots/stores_v19: same columns, same row counts except the portal's later
additions):
  roster.players                       -> ncaa.db player_directory
  roster.recruiting_rankings           -> prep.db recruiting_rankings
  roster.on3_industry_rankings         -> prep.db on3_industry_rankings
  roster.player_prior_league           -> transfers.db player_prior_league
  roster.player_rapm_intl              -> models.db player_rapm_intl_latest
  roster.intl_gamelogs                 -> intl.db intl_gamelogs
  roster.teams                         -> ncaa.db team_directory (team_id, display_name; ncaa.db ``teams`` is per season)
  roster.* (other)                   -> ncaa.db, same names (team_rosters, team_seasons, ncaa_team_ratings, player_rapm,
                                          and the compatibility views ncaa_gamelogs, ncaa_summaries, ncaa_team_boxscores)
  intl.*                               -> intl.db, same names
  national.*                           -> national.db, same names
  events.{tournament_years, boxscores, player_boxscores} -> prep.db hs_tournament_years, hs_boxscores, hs_player_boxscores
  intl_ratings.team_ratings            -> models.db intl_team_ratings_latest
  intl_rapm.calibration_shifts         -> models.db intl_rapm_calibration_shifts_latest
  intl_rapm_rolling.rapm_rolling       -> data/models/intl_rapm_rolling/<latest run>/rapm_rolling.parquet (not SQLite)
  portal_ncaa.*                        -> ncaa.db, same names
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .stores import Stores, _fingerprint

PORTAL_ROOT = Path.home() / "Dropbox/portal_pivot_db"
PORTAL_DBS = ("ncaa", "intl", "national", "prep", "transfers", "models")
STORE_DB = {"roster": "ncaa", "intl": "intl", "national": "national", "events": "prep", "intl_ratings": "models",
            "intl_rapm": "models", "portal_ncaa": "ncaa"}
ROUTE = {("roster", "players"): ("ncaa", "player_directory"),
         ("roster", "recruiting_rankings"): ("prep", "recruiting_rankings"),
         ("roster", "on3_industry_rankings"): ("prep", "on3_industry_rankings"),
         ("roster", "player_prior_league"): ("transfers", "player_prior_league"),
         ("roster", "player_rapm_intl"): ("models", "player_rapm_intl_latest"),
         ("roster", "intl_gamelogs"): ("intl", "intl_gamelogs"),
         ("roster", "teams"): ("ncaa", "team_directory"),          # 2026-11-18: legacy (team_id, display_name) layout
         ("events", "tournament_years"): ("prep", "hs_tournament_years"),
         ("events", "boxscores"): ("prep", "hs_boxscores"),
         ("events", "player_boxscores"): ("prep", "hs_player_boxscores"),
         ("intl_ratings", "team_ratings"): ("models", "intl_team_ratings_latest"),
         ("intl_rapm", "calibration_shifts"): ("models", "intl_rapm_calibration_shifts_latest")}
_TABLE_REF = re.compile(r"\b(FROM|JOIN)\s+\"?([A-Za-z_][A-Za-z0-9_]*)\"?", re.IGNORECASE)


def upstream_for(manifest: dict | None, dob_rule: str = "provider") -> Stores:
    """The stores a table build read, opened read-only for a script that needs more of the same data (forecast inputs,
    figure labels): ``PortalStores`` on the build's own portal directory (a frozen snapshot for v21 on) when the build
    read the portal, else ``Stores`` on the frozen legacy copies (cache/snapshots/stores_v19). Never a sibling's live
    databases (ecosystem rule, 2026-11-18)."""
    payload = (manifest or {}).get("payload", manifest or {})
    source = ((payload.get("upstream") or {}).get("source") or {})
    if (payload.get("config") or {}).get("source") == "portal" or source.get("kind") == "portal_pivot_db":
        return PortalStores(**({"db_dir": Path(source["db_dir"])} if source.get("db_dir") else {}), dob_rule=dob_rule)
    return Stores()


def route(store: str, table: str) -> tuple[str, str]:
    """(portal database, table) for a logical (store, table)."""
    if (store, table) in ROUTE:
        return ROUTE[(store, table)]
    if store not in STORE_DB:
        raise KeyError(f"no portal routing for store {store!r}")
    return STORE_DB[store], table


@dataclass
class PortalStores(Stores):
    """``Stores`` over portal_pivot_db. ``db_dir`` holds ncaa.db, intl.db, ...; ``rolling_dir`` the RAPM parquet runs."""
    db_dir: Path = field(default_factory=lambda: PORTAL_ROOT / "db")
    rolling_dir: Path | None = None
    paths: dict = field(default_factory=dict)
    # D-137: "provider" keeps the stored birth date (accrues after the fact, D-092); "pre_college" keeps it only when
    # prep.dob_evidence shows a source displaying it before the player's first Division I season (KnownBeforeCollege),
    # or, for a player never on a D-I roster, any dated source; otherwise the date is missing and age is masked downstream.
    dob_rule: str = "provider"

    def __post_init__(self):
        if self.dob_rule not in ("provider", "pre_college"):
            raise ValueError("dob_rule must be 'provider' or 'pre_college'")
        self.db_dir = Path(self.db_dir)
        self.paths = {name: self.db_dir / f"{name}.db" for name in PORTAL_DBS}
        missing = [str(p) for p in self.paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"portal databases missing: {missing}")
        if self.rolling_dir is None:
            guess = self.db_dir.parent / "data/models/intl_rapm_rolling"
            self.rolling_dir = guess if guess.is_dir() else None

    # -- routing ------------------------------------------------------------------------------------------------
    def available(self, name: str) -> bool:
        if name == "intl_rapm_rolling":
            return self._rolling_file() is not None
        db = STORE_DB.get(name, name)
        return db in self.paths and Path(self.paths[db]).is_file()

    def has_table(self, store: str, table: str) -> bool:
        if store == "intl_rapm_rolling":
            return table == "rapm_rolling" and self._rolling_file() is not None
        db, t = route(store, table)
        row = self.connection(db).execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?", (t,)).fetchone()
        return row is not None

    def has_column(self, store: str, table: str, column: str) -> bool:
        db, t = route(store, table)
        return any(row[1] == column for row in self.connection(db).execute(f'PRAGMA table_info("{t}")'))

    def frame(self, store: str, sql: str, params=()) -> pd.DataFrame:
        tables = {m.group(2) for m in _TABLE_REF.finditer(sql)}
        routed = {t: route(store, t) for t in tables}
        dbs = {db for db, _ in routed.values()} or {STORE_DB[store]}
        if len(dbs) != 1:
            raise ValueError(f"one query spans several portal databases: {routed}")
        for t, (_, t2) in routed.items():
            if t2 != t:
                sql = re.sub(rf"\b(FROM|JOIN)(\s+)\"?{t}\"?\b", rf"\1\2{t2}", sql, flags=re.IGNORECASE)
        return pd.read_sql_query(sql, self.connection(dbs.pop()), params=params)

    def players(self) -> pd.DataFrame:
        out = super().players()
        if self.dob_rule == "provider":
            return out
        ev = pd.read_sql_query("""SELECT PlayerID AS player_id, MAX(CASE WHEN KnownBeforeCollege = 1 OR FirstD1Season IS NULL THEN 1 ELSE 0 END) AS ok
                                  FROM dob_evidence GROUP BY PlayerID""", self.connection("prep"))
        keep = set(ev.loc[ev["ok"] == 1, "player_id"].astype(int))
        out = out.copy()
        out.loc[~out["player_id"].astype(int).isin(keep), "dob"] = None
        return out

    def intl_season_totals_uncovered(self) -> pd.DataFrame | None:
        """D-139: provider regular-season totals (summed over teams) for player-league-seasons whose box scores are absent
        (``box_coverage = 'none'``), keyed by RealGM player id and league id. Partially covered seasons are left to the
        game channel (one route per period, IMPLEMENTATION_PLAN 2.2)."""
        if not self.has_table("intl", "player_season_coverage"):
            return None
        return pd.read_sql_query("""
            SELECT CAST(source_player_id AS INTEGER) AS player_id, CAST(REPLACE(league_id, 'INTL-', '') AS INTEGER) AS league_id,
                   season, provider_gp AS GP, provider_gs AS GS, provider_min AS MIN, provider_pts AS PTS, provider_fgm AS FGM,
                   provider_fga AS FGA, provider_fg3m AS FG3M, provider_fg3a AS FG3A, provider_ftm AS FTM, provider_fta AS FTA,
                   provider_reb AS TRB, provider_ast AS AST, provider_stl AS STL, provider_blk AS BLK, provider_tov AS TOV, provider_pf AS PF
            FROM player_season_coverage WHERE box_coverage = 'none' AND source_system = 'realgm' AND provider_gp > 0""",
                                 self.connection("intl"))

    def intl_rapm_dated(self) -> tuple | None:
        """D-146: the dated international RAPM of the latest run beside the databases (data/models/intl_rapm_dated/<run>/
        rapm_dated.parquet): one rating per league, player and Monday (de-duplicated over teams: the rating is the same under
        every team of a league), and the league levels of that run (models.intl_rapm_dated_league_levels). None if absent."""
        root = self.db_dir.parent / "data/models/intl_rapm_dated"
        runs = sorted(p for p in root.iterdir() if (p / "rapm_dated.parquet").is_file()) if root.is_dir() else []
        if not runs:
            return None
        run = runs[-1]
        r = pd.read_parquet(run / "rapm_dated.parquet", columns=["league_id", "player_id", "date", "orapm", "drapm", "rapm_sd", "eff_poss"])
        r = r.drop_duplicates(["league_id", "player_id", "date"])
        levels = None
        if self.connection("models").execute("SELECT 1 FROM sqlite_master WHERE name = 'intl_rapm_dated_league_levels'").fetchone():
            levels = pd.read_sql_query("SELECT league_id, date, off_level, def_level FROM intl_rapm_dated_league_levels WHERE run_id = ?",
                                       self.connection("models"), params=(run.name,))
        return r, levels, run.name

    def intl_game_seasons(self) -> pd.DataFrame | None:
        """D-144: the provider's competition season per international game, from the provider's season-specific team
        schedule pages (``intl.game_seasons``, added 2026-11-20). Columns GameID, LeagueID, season, provider_season_id,
        method. None for snapshots taken before the table existed."""
        if not self.has_table("intl", "game_seasons"):
            return None
        cols = {r[1] for r in self.connection("intl").execute('PRAGMA table_info("game_seasons")')}
        season = "season_end_year" if "season_end_year" in cols else "Season"
        method = "Method" if "Method" in cols else "NULL"
        return pd.read_sql_query(f"""SELECT GameID, LeagueID, {season} AS season, provider_season_id, {method} AS method
                                    FROM game_seasons WHERE {season} IS NOT NULL""", self.connection("intl"))

    def intl_stale_league_seasons(self) -> set | None:
        """D-144: every (league, season) named as the old or the new season of a repaired game in ``intl.season_repairs``
        (Field 'boxscores.Season'): ratings fitted on the old June-1 buckets are stale there. None when no repair log exists."""
        if not (self.has_table("intl", "season_repairs") and self.has_table("intl", "game_seasons")):
            return None
        rows = pd.read_sql_query("""SELECT DISTINCT gs.LeagueID AS league, r.OldValues AS old, r.Value AS new
                                    FROM season_repairs r JOIN game_seasons gs USING (GameID)
                                    WHERE r.Field = 'boxscores.Season'""", self.connection("intl"))
        out = set()
        for league, old, new in rows.itertuples(index=False):
            for v in [*str(old).split(","), str(new)]:
                v = v.strip()
                if v and v.lower() not in ("none", "nan", "null"):
                    out.add((int(league), int(float(v))))
        return out

    # -- the one store that is not SQLite -----------------------------------------------------------------------
    def _rolling_file(self) -> Path | None:
        if self.rolling_dir is None or not Path(self.rolling_dir).is_dir():
            return None
        runs = sorted(p for p in Path(self.rolling_dir).iterdir() if (p / "rapm_rolling.parquet").is_file())
        return runs[-1] / "rapm_rolling.parquet" if runs else None

    def intl_rapm_rolling(self) -> pd.DataFrame | None:
        f = self._rolling_file()
        if f is None:
            return None
        return pd.read_parquet(f, columns=["player_id", "season", "league_id", "cutoff_date", "orapm", "drapm", "rapm", "off_equiv"])

    def intl_ratings(self) -> pd.DataFrame | None:
        if not self.has_table("intl_ratings", "team_ratings"):
            return None
        return self.frame("intl_ratings", "SELECT team_id, season, league_id, adj_o, adj_d, adj_pace, adj_o_sd, adj_d_sd FROM team_ratings")

    # -- provenance ---------------------------------------------------------------------------------------------
    def content_probe(self, name: str) -> dict:
        """Row counts and maximum rowids of the portal tables this build reads from database ``name``."""
        out = {}
        con = self.connection(name)
        tables = sorted({t2 for (s, t) in [(s, t) for s, ts in self.PROBE_TABLES.items() for t in ts] if s != "intl_rapm_rolling"
                         for db, t2 in [route(s, t)] if db == name})
        for table in tables:
            try:
                count, max_rowid = con.execute(f'SELECT COUNT(*), MAX(rowid) FROM "{table}"').fetchone()
            except Exception:
                try:
                    count, max_rowid = con.execute(f'SELECT COUNT(*), NULL FROM "{table}"').fetchone()      # views have no rowid
                except Exception:
                    continue
            out[table] = {"rows": int(count), "max_rowid": None if max_rowid is None else int(max_rowid)}
        return out

    def fingerprints(self) -> dict:
        out = super().fingerprints()
        f = self._rolling_file()
        if f is not None:
            out["stores"]["intl_rapm_rolling"] = {**_fingerprint(f), "run": f.parent.name}
        out["source"] = {"kind": "portal_pivot_db", "db_dir": str(self.db_dir), "dob_rule": self.dob_rule}
        return out
