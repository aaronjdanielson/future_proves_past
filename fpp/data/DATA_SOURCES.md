# Data sources: portal_pivot_db as the source of truth

*Status as of 18 November 2026. Decision log entries: D-124 (raw-data audit), D-134 (data requests), D-135 (this
migration), D-137 (birth dates known before college), D-139 (season summaries).*

## Decision

From 17 November 2026, `portal_pivot_db` (`~/Dropbox/portal_pivot_db`) is the single source of the data this repository
reads. The user decided it this way: "rewrite data acquisition such that portal_pivot_db is the source of truth. We can
continue to improve the quality of the data in portal_pivot_db as we finalize the paper."

Until then the table assembler read each sibling project's own store: `roster.db` (ncaa_roster_prediction), kenpom's
`intl.db`, `national.db` and international team ratings, `events.db`, and the international RAPM databases. The portal
consolidates all of them and is where data quality is now improved.

## Rules

1. **Read-only from here.** The portal is opened with `mode=ro` / `query_only` (in code) or `file:...?immutable=1` (ad hoc
   SQL). Nothing in this repository writes to it.
2. **Changes go through the portal's own session, after the user approves each one.** Its session is
   `portal-pivot-db-fa` (find it with `ListAgents`). Questions and read-only checks need no approval; any request that adds
   or changes tables, schemas or scrapes does. The user's words: "you can tell the agent in portal_pivot_db to make changes
   after getting my approval."
3. **Builds read a frozen copy.** The portal is live: it gains current-season games daily. A table build that must be
   reproducible reads a snapshot of the portal's `db/` directory under `cache/snapshots/portal_<date>/`, never the live files.
4. **The paper uses one snapshot.** Later improvements in the portal reach the model only through a deliberate table
   rebuild and refit, each with its own decision-log entry.

## The reader

`fpp/data/portal_stores.py` defines `PortalStores`. It runs every query of `Stores` (`fpp/data/stores.py`) unchanged and
routes each (logical store, table) pair to the portal database and table that hold it. `Stores` stays as it is, so every
existing table set can still be reproduced from its recorded sources. Tests: `tests/test_portal_stores.py`.

| What the code reads (store, table) | Where it lives in the portal |
|---|---|
| roster `players` | `ncaa.db` `player_directory` |
| roster `recruiting_rankings`, `on3_industry_rankings` | `prep.db`, same names |
| roster `player_prior_league` | `transfers.db` `player_prior_league` |
| roster `player_rapm_intl` | `models.db` `player_rapm_intl_latest` |
| roster `intl_gamelogs` | `intl.db` `intl_gamelogs` |
| roster, all other tables (`team_rosters`, `team_seasons`, `ncaa_team_ratings`, `player_rapm`, `ncaa_gamelogs`, `ncaa_summaries`, `ncaa_team_boxscores`) | `ncaa.db`, same names (the last three are compatibility views over the portal's canonical tables) |
| intl, all tables (`leagues`, `league_seasons`, `competition_periods`, `team_history`, `boxscores`, `player_boxscores`) | `intl.db`, same names |
| national, all tables | `national.db`, same names |
| events `tournament_years`, `boxscores`, `player_boxscores` | `prep.db` `hs_tournament_years`, `hs_boxscores`, `hs_player_boxscores` |
| intl_ratings `team_ratings` | `models.db` `intl_team_ratings_latest` |
| intl_rapm `calibration_shifts` | `models.db` `intl_rapm_calibration_shifts_latest` |
| intl_rapm_rolling `rapm_rolling` | `data/models/intl_rapm_rolling/<latest run>/rapm_rolling.parquet` (a parquet file, not SQLite) |
| portal_ncaa (lower-division season lines), all tables | `ncaa.db`, same names |

The portal documents the same mapping from its side in `docs/RUNBOOK.md`, section 4.

## What has been verified

**Inventory (17 November).** Every table and column the code selects exists in the portal. Row counts match our last
frozen copy of the old stores (`cache/snapshots/stores_v19`, used to build tables v19) except for the portal's later
additions: current-season games and season lines, and 11 more league-seasons. One table goes the other way:
`player_summaries` has 183,949 rows in the portal against 185,633 in our snapshot. That is not yet explained.

**Eighteen small reads compared value by value** against the same reads from `stores_v19`. Fifteen are identical:
players, recruiting rankings, On3 rankings, NCAA team ratings, team seasons, NCAA RAPM, international RAPM, leagues,
competition periods, team history, international team ratings, calibration shifts, both tournament edition lists, event box
scores and rosters. The other three differ only by newer data:
- prior league has the same rows, of which 8 are newer in the portal;
- league seasons has 11 more rows;
- the lower-division summaries are the unexplained row difference noted above.

**Large reads (17 November, `docs/PORTAL_READS_VERIFICATION.md`).** Identical to the old stores: NCAA team games,
international team and player games (3.5 million lines), national team and player games, event games, junior-college lines,
rolling RAPM. The NCAA game logs differ by improvements (opponent ids filled for 32,468 lines, a few stat corrections). The
NCAA summaries showed a portal parser bug (season minutes read as 0); the user approved the repair and 1,244 rows were
restored. The unexplained `player_summaries` row difference above was non-Division-I seasons that the old view returned as
Division I seasons; the portal now stores them under their real level.

## Migration plan

| Step | What | Status |
|---|---|---|
| 1 | Freeze a portal snapshot under `cache/snapshots/portal_<date>/` (about 3.4 GB; `scripts/snapshot_portal.sh`) | waits for the portal's schedule fill (evening of 19 November at the earliest) |
| 2 | Compare every large read against `stores_v19` | done 17 November |
| 3 | Build tables from the live portal with the v19 settings; compare with tables v19 field by field; explain every difference | done 17 November (rehearsal builds `cache/tables_portal_dryrun*`) |
| 4 | Make the portal the source of the next tables (`fpp build-tables --source portal --dob-rule pre_college`); keep `Stores` only for reproducing old tables | ready (`scripts/build_v21.sh`) |
| 5 | Fix one portal snapshot for the paper | the step-1 snapshot, tables v21 |

## Data requested from the portal (17 November)

Sent to the portal session at the user's request ("you can pass instructions to the agent in that repo"). Its feasibility
reply, and what was decided:

| Request | Finding | Decision |
|---|---|---|
| High-school and grassroots season statistics for incoming freshmen | About 1,300 first-year players a season come from high school, and 91% have neither tower games nor a season line. No source has both enough seasons to train on and permitted access. RealGM circuits have 2018–19 only (in `prep.aau_player_seasons`). Proballers and Eurobasket are blocked by robots.txt, MaxPreps by terms of service, and Overtime Elite is too small | Stopped |
| Birth dates known before college, with source and date | The current dates accrue after the fact: 71% of 2013–14 domestic freshmen have one, 8% of 2025–26 freshmen. Planned: a table dated by first FIBA youth or showcase game | Proceeding |
| Dated preseason rosters back to 2013–14 | Feasible from archived ESPN roster pages, nearest capture to 1 October per team-season | Proceeding |
| Later-career international games | Our lines cover 76% of the provider's later-career season totals. A coverage view, plus a RealGM fetch of 10,182 international games of 2015–2026 never collected (3,384 in the worst-covered leagues) | **Fetch approved by the user** |
| International team ratings and RAPM tables | Already in `models.db`, identical to our copies | Done |

None of these new data reach the model until a table rebuild and refit is decided.

## Known data limitations that remain

- **High-school freshmen** have no season statistics in any store.
- **Birth dates are hindsight:** players with a stored date played 357 minutes on average in their first season against
  204 without, so "missing" carries outcome information (D-092; open).
- **Roster membership in historical seasons is the final stat sheet,** not the roster known on 1 October. This matters for
  the destination inputs and for any team-minutes correction.
