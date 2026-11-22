# What the game tower reads

*Status as of 18 November 2026. Decision log entries: D-101, D-133 (lower-division season lines), D-136 (per-game usage
block), D-137 (the refit and its candidates), D-138 (per-game team shares), D-139 (the season-summary channel), D-140 (the
walk-forward evaluation). Field lists: `fpp/model/features.py` (`CONTINUOUS`, `BLOCK_GAME_FIELDS`, `BLOCK_STATIC_FIELDS`,
`SUMMARY_FIELDS`).*

## Per game, in the current model (schema v10)

For every tracked game before the forecast cutoff the tower encodes one row:

| Group | Fields |
|---|---|
| The player's line | minutes; two-point, three-point and free-throw attempts and makes; offensive and defensive rebounds, assists, steals, blocks, turnovers, fouls; points (counts on a log scale); two-point, three-point and free-throw percentage |
| The game | regulation minutes, overtime periods, home, starter, whether the line is certified complete |
| The teams | team points, opponent points, margin |
| Strength | team and opponent ratings (offence, defence, pace), their historical win rate and placement, the opponent's record |
| Time | the player's age at the game, plus the clock features (time to cutoff, recency, gaps, season boundaries) |
| Categories | competition, kind of competition, country, age group, division, source |

**Shares of the team's game.** The player's share of minutes and his share of his team's points are implicit: the network
can form them from differences of logged inputs. His shares of the team's field-goal attempts, rebounds, assists and
turnovers, his usage, and the game's possessions are **not available**, because the tower receives no team totals other than
points.

## The per-game usage block (not in the current model)

The tables already carry these shares as an optional block, `usage`: usage rate, shares of team points, field-goal
attempts, assists, rebounds and turnovers, team possessions, the player's minutes rank on his team, and the number of team
contributors.

**History.** Tried once, together with the international RAPM block, on schema-v9 variants (D-098 era). The pair cost
international entrants about 0.7 to 0.96 nats per player, and removing `usage` from that block set helped slightly (+0.18
against +0.16 for all units). It was never tested alone, nor on the current schema.

**What replaced the D-136 experiment.** That separate test was stopped before it ran (D-137): the model is being refit on
new tables, and the usage question is now one of four candidate configurations chosen by in-time validation (below).

## Per-game team shares (D-138, tables v21)

At the user's request every major statistic now has two shares per game, because "they measure different concepts" and
are "both important":

| Field | Definition | What it measures |
|---|---|---|
| `min_share` | player's minutes / team's minutes | his share of the floor time |
| `abs_s` | player's s / team's s | how much of the team's production of s he provides |
| `rel_s` | (player's s / total) / (player's minutes / team's minutes) | his rate of s while on the floor, relative to the team's; 1 = his share of s equals his share of minutes |

Here s is each of points, two-point and three-point attempts, free-throw attempts, offensive and defensive rebounds,
assists, steals, blocks, turnovers and fouls.
- **Team totals and team minutes** are summed over the team's recorded lines of that game, so numerator and denominator come
  from the same lines.
- **Rebounds:** the relative share follows the user's formula, rebounds / (minute share × total rebounds), with the total
  being the rebounds available. For offensive rebounds that is the team's offensive plus the opponent's defensive
  rebounds; for defensive rebounds, the reverse, taken from the opponent's lines in the same game. It is missing unless
  exactly two teams have lines.
- **Minutes share stands in for possession share.** Possessions on the floor are not in box scores, and both teams play the
  same possessions.
- **Missing values and clipping:** relative shares are missing under one minute or when the total is zero, are clipped at
  10, and are read on a log scale. Absolute shares are clipped to [0, 1].

The fields form the feature block `team_shares` (23 per-game fields).

## The refit and its candidates (D-137)

The model is being refit on tables v21, built from a frozen portal_pivot_db snapshot with birth dates used only when known
before college. Four configurations are fitted, each with both arms and both cross-stopping halves (fold 2026):
- **C0:** the current blocks (prior_league, destination, on3).
- **C1:** C0 plus `lower_div` and `ld_shooting`.
- **C2:** C0 plus `usage` and `team_shares`.
- **C3:** C0 plus the season-summary channel (below).

One is chosen by in-time validation: the later-career fits' best stopping score on the held-out half of 2024–25. The rule
was fixed in advance, and no 2025–26 score is read before the choice. Only the chosen configuration is then scored on
2025–26. Scripts: `scripts/cand_lane{1,2}.sh`, `scripts/select_candidate.py` (writes `docs/CANDIDATE_SELECTION.{md,json}`;
the JSON names the chosen blocks and flags for the later lanes), then `scripts/test_2026.sh` (the 2025–26 test) and the
walk-forward lanes `scripts/wf_lane.sh` / `scripts/wf_collect.sh` (D-140: the chosen configuration retrained as of every season
from 2012–13, compared with ridge, boosted trees and a Gaussian process refitted every year).

## Players the tower cannot see

The tower sees only games in the stores: international clubs, national teams, a few showcase events, and earlier
Division I games. Junior-college, NAIA and Division II/III games are not there. Of 809 first-year players in 2022–23 and
2023–24 with a lower-division season, 656 (81%) have no tower games at all.

The principle, in the user's words: "if a game tower isn't observed we should have their summary stats by season." Coverage
of first-year players from 2018–19 to 2025–26:

| Came from | Players | With tower games | With a season summary line |
|---|---|---|---|
| Junior college / NAIA | 2,379 | 9% | 95% |
| Division II | 624 | 35% | 96% |
| Division III | 147 | 41% | 89% |
| High school or unknown | 10,300 | 7% | 2% (91% have neither) |
| International or Division I transfer | 697 | 100% | — |

The season lines enter as static inputs. They come from RealGM summary pages and the NJCAA/CCCAA tables, by the player's
last lower-division season (`fpp/data/assemble.py`, `attach_lower_division`):
- `lower_div` (D-101): games, minutes per game, start share, per-40 points, rebounds, assists, steals plus blocks,
  turnovers and attempts, share of attempts from three, free-throw rate, true shooting, seasons played, gap. Not in the
  current model: on schema v9 it gained +0.20 to +0.32 nats per player without history but cost entrants on one fold.
- `ld_shooting` (D-133): the same season's three-point and free-throw attempts and percentages, shrunk toward fixed rates
  (100 attempts at 35% and 30 at 70%). It was added because the player's own lower-division shooting is the one
  three-point signal available before college for domestic players (D-132).

Both blocks form candidate C1 of the refit on tables v21 (D-137, above); the separate D-133 experiment was stopped before it
ran.

## The season-summary channel (D-139, candidate C3)

The user's principle: the architecture "should take season summaries for every player who has one and a gamelog-based game
tower for every player who has one". The table `season_summaries` (tables v21) holds one record per player-season with no game
rows behind it, so each period enters by one route only:
- every lower-division season (junior college, NAIA, Division II/III), not only the last;
- Division I seasons without game logs;
- international league-seasons whose box scores are absent (the provider's season totals, from the portal's
  `intl.player_season_coverage` with `box_coverage = 'none'`); partly covered seasons stay with the games.

Each record carries 20 fields: log games and minutes, minutes per game, start share, per-40 points, rebounds, assists,
steals, blocks, turnovers, fouls and attempts (all, three-point, free throws), two-, three- and free-throw percentage
(at least 5 attempts), share of attempts from three, league strength (international records) and years before the target
season. A `SummaryEncoder` (an MLP over fields, masks and a level embedding; minutes-weighted mean) fills the summary slot
of each channel's fusion, so a player known only from summaries counts as having history.

Leakage rules (tests in `tests/test_summary_channel.py`): a record is released the day after its season's conventional end
(30 April college, 30 June international) and enters only after release; college records come only from earlier seasons;
the strict control loses every international record whose season ends after the first NCAA season; normalization uses
records released by the training cutoff, held-out players excluded. Limitation: a later career known only from season
totals creates no reconstruction example of its own; its summaries enter alongside games of the same career only.

High-school freshmen remain the gap. No permitted source with enough seasons was found (see `fpp/data/DATA_SOURCES.md`).
