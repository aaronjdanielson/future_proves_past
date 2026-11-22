"""2026-11-20: the training index is built from INDEX_COLUMNS only; it must equal the index built from the full frame."""
import numpy as np
import pandas as pd

from fpp.data.folds import player_index
from fpp.experiments.train import INDEX_COLUMNS


def test_slim_index_equals_full_index():
    rng = np.random.default_rng(0)
    n = 400
    g = pd.DataFrame({"player_id": rng.integers(1, 30, n), "source": rng.choice(["ncaa", "intl", "national"], n),
                      "season_guard": rng.choice(["", "", "overlong_merge_unresolved"], n),
                      "date": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n), unit="D"),
                      "season": rng.integers(2020, 2023, n), "record_id": [f"r{i:04d}" for i in rng.permutation(n)],
                      "minutes": rng.random(n), "extra_text": "x"})
    g["release_date"] = g["date"] + pd.Timedelta(days=1)
    full, slim = player_index(g), player_index(g[list(INDEX_COLUMNS)])
    assert list(full) == list(slim)
    for p in full:
        assert list(full[p]["record_id"]) == list(slim[p]["record_id"])
        for c in ("date", "release_date", "season"):
            assert (full[p][c].to_numpy() == slim[p][c].to_numpy()).all()
