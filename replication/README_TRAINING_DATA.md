# Training data for the model

`fpp_training_tables_v22.zip` is the data the paper's model was trained on: the tables `fpp` reads to train every fit and to issue every forecast. It is a release asset, not part of the repository (1.03 GB).

The paper's numbers, tables and figures do not need it. They are regenerated from the much smaller `fpp_paper_inputs_v22.zip` (see `replication/README_PAPER.md`). These tables are for retraining the model or building on it.

## Steps

From the repository root:

```sh
# 1. download the release asset fpp_training_tables_v22.zip into replication/dist/
mkdir -p replication/dist
# 2. check the download
shasum -a 256 -c replication/RELEASE_TRAINING_TABLES.sha256
# 3. unpack it into the repository root; this creates cache/tables_v22/
unzip replication/dist/fpp_training_tables_v22.zip -d .
# 4. check every table against the manifest (SHA-256 and row count of each file)
python3 -c "from pathlib import Path; from fpp.data.tables import read_tables; read_tables(Path('cache/tables_v22'))"
```

Every `fpp` command that needs data takes the folder as `--tables cache/tables_v22` (for training, see `python3 -m fpp train --help`). The supplementary material lists every fit used for the paper (its Table 2), with the seasons each was trained on and stopped on.

## What the archive contains

`cache/tables_v22/`, with `manifest.json` and ten Parquet tables:

| Table | Rows | Contents |
|---|---:|---|
| `games.parquet` | 7,933,157 | one row per player per game: NCAA, international club, national-team and event games, with box-score line, score, team strengths, age and date |
| `units.parquet` | 125,063 | one row per player per NCAA team season: the forecast targets and the destination's profile |
| `players.parquet` | 73,189 | player id, date of birth, nationality, height, weight, position |
| `season_summaries.parquet` | 29,386 | season lines where game-by-game data are missing (lower divisions, some international seasons) |
| `lower_division_lines.parquet` | 27,235 | junior-college and lower-division season lines |
| `intl_rapm_anchor.parquet` | 192,144 | international plus-minus ratings by player and season |
| `player_prior_league.parquet` | 135,259 | the category of league each player came from |
| `destination_context.parquet` | 8,788 | returning minutes, points and ratings by NCAA team season |
| `on3_rankings.parquet` | 4,644 | recruiting rankings |
| `competition_periods.parquet` | 1,930 | the season dates of each international competition |

## How it differs from the tables used for the paper's fits

- `players.parquet` has no `name` column. Players appear only under the ids used throughout the tables.
- Exact dates of birth are kept. The model uses them for a player's age at each game and at the forecast date, so the forecasts cannot be reproduced without them.
- The manifest's description of the upstream source is reduced to "data hub (not public)". The data hub the tables were built from is not released.
- Every other table and column is byte-identical to the tables used for the paper's fits. The manifest's `release` entry lists these changes and records the SHA-256 of the original manifest payload.
