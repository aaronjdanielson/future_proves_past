"""Review 2026-11-27, data side: the strict control's recruiting status (finding 2), standings release dates (finding 3),
the deployment's evaluation set (finding 11) and the additional findings on history cohorts, nested backward windows,
international season summaries and the later-career auxiliary target. Everything runs on small synthetic frames."""
import unittest
from datetime import date

import numpy as np
import pandas as pd

from fpp.data.assemble import _attach_team_history, _evidence_profile, recruit_status, season_summaries_table
from fpp.data.folds import Fold, fold_membership, reconstruction_windows, season_periods
from fpp.data.records import SeasonPeriod
from fpp.data.windows import build_windows
from fpp.experiments.train import stop_player_rule
from fpp.model import features as F
from fpp.model.dataset import FOLD_SAFE_PREPROCESSING, FoldDataset, future_targets, strict_pathway_statics
from tests.review4_tables import _game, synthetic_tables
from tests.test_assemble import _records, _synthetic_player

PROFILE = ["n_intl_games", "n_national_games", "n_national_nonusa_games", "n_event_games", "n_ncaa_prior_games", "tracked_minutes",
           "n_competitions", "first_tracked_date", "last_tracked_date", "days_since_last_tracked", "last_team_adj_o", "last_team_adj_d",
           "last_team_adj_pace", "last_team_adj_o_sd", "last_team_adj_d_sd", "last_team_strength_date", "n_visible_history_games"]


def _assembled(tables: dict) -> dict:
    """The units' history counts and recruiting status recomputed from the games exactly as the assembler does."""
    units = tables["units"].drop(columns=[c for c in PROFILE if c in tables["units"]])
    units = _evidence_profile(units, tables["games"])
    units["recruit_status"] = recruit_status(units)
    return {**tables, "units": units}


def _with_summer_national_game(tables: dict, player: int) -> dict:
    """One Canadian national-team game the summer after the player's first NCAA season."""
    first = int(tables["units"].loc[tables["units"]["player_id"] == player, "season"].min())
    row = _game(np.random.default_rng(5), player=player, gid=99999, date=f"{first}-07-20", season=first + 1, source="national",
                competition="FIBA-AmeriCup", competition_id=500, minutes=12.0, team_is_usa=False)
    return {**tables, "games": pd.concat([tables["games"], pd.DataFrame([row])], ignore_index=True)}


def _strict_dataset(tables: dict) -> FoldDataset:
    fold = Fold(2023, "development")
    store = F.GameStore.from_frame(tables["games"], dobs=F.player_dobs(tables), schema=F.resolve_schema("v10", (), tables["units"]),
                                   row_guard=True)
    return FoldDataset.build(tables, fold, store, exclude_post_first_season=True, seed=1, preprocessing=FOLD_SAFE_PREPROCESSING,
                             stop_players=stop_player_rule(2023))


def _domestic_returner(tables: dict) -> int:
    u = tables["units"]
    counts = u.groupby("player_id")["season"].nunique()
    domestic = u.loc[~u["intl_history"].astype(bool), "player_id"]
    return int(next(p for p in domestic.unique() if counts[p] >= 2 and u.loc[u["player_id"] == p, "season"].min() <= 2021))


class StrictControlRecruitStatusTests(unittest.TestCase):
    """Finding 2: a game the strict control removes cannot change any of its model inputs, static ones included."""

    def setUp(self):
        self.base = _assembled(synthetic_tables())
        self.player = _domestic_returner(self.base)
        self.later = _assembled(_with_summer_national_game(self.base, self.player))

    def test_the_assembled_status_carries_the_removed_game(self):
        u = self.later["units"]
        soph = u[(u["player_id"] == self.player) & ~u["first_year"]]
        self.assertTrue((soph["recruit_status"] == "not_rankable_international").all())        # what the tables say
        fixed = strict_pathway_statics(soph, self.later["games"], u)
        self.assertTrue((fixed["recruit_status"] == "unranked_domestic").all())                # the admissible history says
        fresh = u[(u["player_id"] == self.player) & u["first_year"]]
        pd.testing.assert_frame_equal(strict_pathway_statics(fresh, self.later["games"], u), fresh)

    def test_every_strict_control_input_is_unchanged(self):
        a, b = _strict_dataset(self.base), _strict_dataset(self.later)
        self.assertEqual(a.store.vocab, b.store.vocab)
        np.testing.assert_array_equal(a.normalizer.mu, b.normalizer.mu)
        for ea, eb in zip(a.training_examples() + a.evaluation_examples(), b.training_examples() + b.evaluation_examples()):
            self.assertEqual(ea.unit_id, eb.unit_id)
            np.testing.assert_array_equal(ea.static_cats, eb.static_cats)
            np.testing.assert_array_equal(ea.static, eb.static)
            np.testing.assert_array_equal(ea.time, eb.time)
            for ch in ("intl", "ncaa"):
                for key in ("x", "mask", "cats", "clocks"):
                    np.testing.assert_array_equal(getattr(getattr(ea, ch), key), getattr(getattr(eb, ch), key))


class StandingsAvailabilityTests(unittest.TestCase):
    """Finding 3: a fallback record keeps the release date of the competition it comes from."""

    def _attach(self, history):
        leagues = pd.DataFrame({"LeagueID": [1, 2], "Name": ["League A", "Cup B"]})
        team = pd.DataFrame({"GameID": [1], "TeamID": [100], "opp_id": [200], "LeagueID": [2], "Season": [2025]})
        bucket_end = pd.DataFrame({"LeagueID": [1, 2], "Season": [2025, 2025],
                                   "bucket_end": pd.to_datetime(["2024-11-10", "2024-06-01"])})   # A ends after the June cup
        return _attach_team_history(team, history, leagues, bucket_end, lag_days=1).iloc[0]

    def test_fallback_is_dated_by_its_own_league(self):
        history = pd.DataFrame({"TeamID": [100, 200], "Season": ["2025", "2025"], "Record": ["20-10", "15-15"],
                                "Placement": ["1st", "6th"], "LeagueName": ["League A", "League A"]})
        row = self._attach(history)
        self.assertEqual(row["team_hist_winpct"], 20 / 30)
        self.assertEqual(row["team_hist_available"], pd.Timestamp("2024-11-11"))               # League A's end, not the cup's
        self.assertEqual(row["opp_hist_available"], pd.Timestamp("2024-11-11"))
        # An October 1 forecast cannot read it.
        games = pd.DataFrame({"team_hist_available": [row["team_hist_available"]]})
        self.assertGreater(pd.Timestamp(games["team_hist_available"].iloc[0]), pd.Timestamp("2024-10-01"))

    def test_fallback_of_unknown_competition_is_masked(self):
        history = pd.DataFrame({"TeamID": [100], "Season": ["2025"], "Record": ["20-10"], "Placement": ["1st"],
                                "LeagueName": ["Unmapped League"]})
        row = self._attach(history)
        self.assertTrue(np.isnan(row["team_hist_winpct"]) and np.isnan(row["team_hist_placement"]))
        self.assertTrue(pd.isna(row["team_hist_available"]))

    def test_own_league_record_keeps_the_game_league_date(self):
        history = pd.DataFrame({"TeamID": [100, 100], "Season": ["2025", "2025"], "Record": ["5-0", "20-10"],
                                "Placement": ["1st", "1st"], "LeagueName": ["Cup B", "League A"]})
        row = self._attach(history)
        self.assertEqual(row["team_hist_winpct"], 1.0)
        self.assertEqual(row["team_hist_available"], pd.Timestamp("2024-06-02"))


class DeploymentMembershipTests(unittest.TestCase):
    """Finding 11: a deployment replayed on tables that already carry the target season's labels is unchanged."""

    def test_replay_with_target_labels(self):
        without = synthetic_tables(label_seasons=range(2019, 2023))
        with_labels = synthetic_tables()
        fold = Fold(2023, "deployment")
        a, b = fold_membership(without, fold), fold_membership(with_labels, fold)
        self.assertGreater(int(with_labels["units"].query("season == 2023")["intl_entrant"].sum()), 0)
        self.assertEqual(len(a["evaluation_units"]), 0)
        self.assertEqual(len(b["evaluation_units"]), 0)
        self.assertEqual(a["heldout_players"], b["heldout_players"])
        self.assertEqual(list(a["train_units"]["unit_id"]), list(b["train_units"]["unit_id"]))
        self.assertEqual(a["windows"].to_dict(orient="records"), b["windows"].to_dict(orient="records"))
        self.assertGreater(len(fold_membership(with_labels, Fold(2023, "selection"))["evaluation_units"]), 0)   # folds still score


class HistoryCohortTests(unittest.TestCase):
    """A game the row guard removes is counted in the cohort flags but not among the visible games."""

    def test_visible_count(self):
        g = pd.DataFrame([_game(np.random.default_rng(1), player=1, gid=1, date="2022-01-10", season=2022, source="intl",
                                competition="L1", competition_id=11, minutes=10.0, guard="overlong_merge_unresolved")])
        units = pd.DataFrame({"unit_id": ["1:2023:1"], "player_id": [1], "season": [2023], "forecast_cutoff": [pd.Timestamp("2022-10-01")]})
        out = _evidence_profile(units, g).iloc[0]
        self.assertEqual((out["n_intl_games"], out["n_visible_history_games"]), (1, 0))

    def test_run_summary_names_the_definition(self):
        from fpp.experiments.train import history_cohort_summary
        units = pd.DataFrame({"intl_entrant": [True, False], "first_year": [True, True], "intl_history": [True, False],
                              "n_intl_games": [1, 0], "n_national_games": [0, 0], "n_event_games": [0, 0]})
        s = history_cohort_summary(units, np.array([0, 0]))
        self.assertEqual(s["intl_entrant_with_no_visible_games"], 1)
        self.assertIn("unresolved periods included", s["definition"])


class NestedWindowTests(unittest.TestCase):
    """A later-starting period that ends earlier must not shrink the window as k grows (both implementations)."""

    def test_windows_nest(self):
        games = _synthetic_player([("2023-07-10", 2024), ("2024-01-10", 2024), ("2023-07-20", 2023)])
        periods = pd.DataFrame({"source": "intl", "competition_id": [1, 2], "competition": ["L", "T"], "season": [2024, 2023],
                                "start": pd.to_datetime(["2023-06-01", "2023-07-01"]), "end": pd.to_datetime(["2024-05-31", "2023-08-15"])})

        class Unit:
            unit_id, player_id, season = "1:2023:9", 1, 2023
            period_end = pd.Timestamp("2023-03-10")
            forecast_cutoff = pd.Timestamp("2022-10-01")

        ours = reconstruction_windows(Unit(), games, Fold(2026, "development"), season_periods(periods), k_values=(1, 2, None))
        sets = {k: set(w["record_ids"]) for w in ours for k in w["k"]}
        self.assertLessEqual(sets[1], sets[2])
        self.assertLessEqual(sets[2], sets[None])
        oracle = build_windows(player_id="1", target_season=2023, target_start=date(2022, 11, 5), target_end=date(2023, 3, 10),
                               forecast_cutoff=date(2022, 10, 1), training_cutoff=date(2025, 9, 30), direction="+",
                               games=_records(games), k_values=(1, 2, None),
                               season_periods=[SeasonPeriod(2024, date(2023, 6, 1), date(2024, 5, 31)),
                                               SeasonPeriod(2023, date(2023, 7, 1), date(2023, 8, 15))])
        osets = {k: {g.record_id for g in w.history.games} for w in oracle for k in w.requested_k}
        self.assertEqual(osets, sets)


class _SummaryStores:
    def college_season_lines(self):
        return None

    def intl_season_totals_uncovered(self):
        return pd.DataFrame({"player_id": [1, 1], "season": [2025, 2025], "league_id": [11, 12], "GP": [10, 8], "MIN": [200, 150],
                             "PTS": [80, 60]})

    def league_calibration_shifts(self):
        return None


class InternationalSummaryDateTests(unittest.TestCase):
    def test_totals_are_dated_by_their_competition_season(self):
        # Review 2026-11-30: the later of the tracked end and the conventional 30 June end; an undated total is kept with the
        # conventional end (tests/test_review_round5.py covers the rule in full).
        periods = pd.DataFrame({"source": ["intl"], "competition_id": [11], "season": [2025],
                                "start": pd.to_datetime(["2024-03-01"]), "end": pd.to_datetime(["2024-11-10"])})
        out = season_summaries_table(_SummaryStores(), pd.DataFrame({"source": [], "player_id": [], "season": []}), None, periods)
        self.assertEqual(sorted(out["competition_id"]), [11, 12])                                # league 12 has no dated season: kept
        self.assertEqual(list(out["release_date"]), [pd.Timestamp("2025-07-01")] * 2)           # tracked end earlier: 1 July
        none = season_summaries_table(_SummaryStores(), pd.DataFrame({"source": [], "player_id": [], "season": []}), None, None)
        self.assertEqual(list(none["release_date"]), [pd.Timestamp("2025-07-01")] * 2)          # no dated source: conventional end


class FutureTargetTests(unittest.TestCase):
    """--future-weight: a later NCAA return in newer tables leaves the fold's targets unchanged."""

    def _tables(self, extra_unit=False):
        units, games, gid = [], [], 1
        for p in (1, 2, 3):
            units.append({"unit_id": f"{p}:2019:1", "player_id": p, "season": 2019, "period_end": pd.Timestamp("2019-03-10"),
                          "release_date": pd.Timestamp("2019-03-11")})
            for k in range(12):
                d = pd.Timestamp("2019-10-01") + pd.Timedelta(days=10 * k)
                games.append({"source": "intl", "player_id": p, "date": d, "release_date": d + pd.Timedelta(days=1), "minutes": 20.0 + p,
                              "pts": 10 + p, "orb": 1, "drb": 2, "ast": p})
                gid += 1
        if extra_unit:
            units.append({"unit_id": "1:2024:1", "player_id": 1, "season": 2024, "period_end": pd.Timestamp("2024-03-10"),
                          "release_date": pd.Timestamp("2024-03-11")})
        return {"units": pd.DataFrame(units), "games": pd.DataFrame(games)}

    def test_appended_return_changes_nothing(self):
        fold = Fold(2022, "development")
        a, b = self._tables(), self._tables(extra_unit=True)
        train = a["units"]
        ta, tb = future_targets(a, fold, train, set()), future_targets(b, fold, train, set())
        self.assertEqual(len(ta), 3)
        pd.testing.assert_series_equal(ta, tb)


if __name__ == "__main__":
    unittest.main()
