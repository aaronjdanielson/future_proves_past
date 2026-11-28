"""Review 2026-11-27, fitted preprocessing and the optional paths: stopping outcomes leave the fitted statistics (finding 4),
category codes come from the fold's fitting rows (finding 6), constant and never-observed fields, summary statistics travel
with the model, pool targets keep the assembler's flags, the pool cache key covers the head initialization, and the
volume-aware makes law reaches distillation and the shooting-only calibration scorer."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import betabinom

from fpp.data.folds import Fold
from fpp.experiments.train import cross_stop_parts, pool_settings, stop_player_rule
from fpp.model import features as F
from fpp.model.artifact import FittedModel, load_fitted_model, save_fitted_model
from fpp.model.dataset import FOLD_SAFE_PREPROCESSING, FoldDataset, resolve_preprocessing
from fpp.model.pool import PoolSampler
from fpp.model.production import VOLUME_CENTER, volume_shapes
from tests.review4_tables import _game, synthetic_tables
from tests.test_features import _games
from tests.test_pool_and_arms import _pool_games

FOLD = Fold(2023, "development")


def _build(tables, preprocessing=FOLD_SAFE_PREPROCESSING, rule=None):
    store = F.GameStore.from_frame(tables["games"], dobs=F.player_dobs(tables), schema=F.resolve_schema("v10", (), tables["units"]),
                                   row_guard=True)
    return FoldDataset.build(tables, FOLD, store, seed=1, preprocessing=preprocessing,
                             stop_players=stop_player_rule(2023) if rule is None else rule)


def _bump_stop_minutes(tables, player):
    """The stopping player's stopping-season (2022) NCAA minutes: 10 → 35 in every game, after his 1 October forecast."""
    g = tables["games"].copy()
    hit = (g["player_id"] == player) & (g["source"] == "ncaa") & (g["season"] == 2022)
    assert hit.any()
    g.loc[hit, "minutes"] = np.where(g.loc[hit, "minutes"] == 35.0, 10.0, 35.0)
    return {**tables, "games": g}


def _stop_player_with_games(tables, players=None):
    u, g = tables["units"], tables["games"]
    cands = set(u.loc[(u["season"] == 2022) & u["likelihood_eligible"], "player_id"]) if players is None else set(players)
    played = set(g.loc[(g["source"] == "ncaa") & (g["season"] == 2022), "player_id"])
    return int(sorted(cands & played)[0])


class StoppingOutcomeTests(unittest.TestCase):
    """Finding 4."""

    def setUp(self):
        self.tables = synthetic_tables()

    def test_perturbing_a_stopping_outcome_leaves_preprocessing_identical(self):
        player = _stop_player_with_games(self.tables)
        a, b = _build(self.tables), _build(_bump_stop_minutes(self.tables, player))
        for k in ("mu", "sigma", "static_mu", "static_sigma"):
            np.testing.assert_array_equal(getattr(a.normalizer, k), getattr(b.normalizer, k))
        self.assertEqual(a.store.vocab, b.store.vocab)
        # the legacy rules (every saved run) did read it
        la, lb = _build(self.tables, None), _build(_bump_stop_minutes(self.tables, player), None)
        self.assertFalse(np.array_equal(la.normalizer.mu, lb.normalizer.mu))

    def test_cross_stopping_keeps_the_training_part(self):
        season = set(self.tables["units"].loc[self.tables["units"]["season"] == 2022, "player_id"])
        stop, train = cross_stop_parts(season, 2)
        rule = stop_player_rule(2023, cross_stop=0, cross_stop_folds=2)
        stopper, trainer = _stop_player_with_games(self.tables, stop), _stop_player_with_games(self.tables, train)
        base = _build(self.tables, rule=rule)
        same = _build(_bump_stop_minutes(self.tables, stopper), rule=rule)
        moved = _build(_bump_stop_minutes(self.tables, trainer), rule=rule)
        np.testing.assert_array_equal(base.normalizer.mu, same.normalizer.mu)
        self.assertFalse(np.array_equal(base.normalizer.mu, moved.normalizer.mu))    # the training part's labels are fitting data

    def test_rules_are_validated(self):
        self.assertEqual(resolve_preprocessing(None)["vocabulary"], "all_rows")
        with self.assertRaises(ValueError):
            resolve_preprocessing({"vocabulary": "everything"})
        with self.assertRaises(ValueError):
            store = F.GameStore.from_frame(self.tables["games"])
            FoldDataset.build(self.tables, FOLD, store, preprocessing=FOLD_SAFE_PREPROCESSING)   # no stopping players given


class VocabularyTests(unittest.TestCase):
    """Finding 6: appending a future season leaves the fold's vocabulary and encoded historical inputs unchanged."""

    def test_future_league_does_not_renumber(self):
        tables = synthetic_tables()
        row = _game(np.random.default_rng(3), player=1, gid=77777, date="2030-01-05", season=2030, source="intl",
                    competition="AAA-New-League", competition_id=999, minutes=20.0)
        later = {**tables, "games": pd.concat([tables["games"], pd.DataFrame([row])], ignore_index=True)}
        a, b = _build(tables), _build(later)
        self.assertEqual(a.store.vocab, b.store.vocab)
        self.assertNotIn("AAA-New-League", b.store.vocab["competition"])
        for ea, eb in zip(a.evaluation_examples() + a.training_examples(), b.evaluation_examples() + b.training_examples()):
            np.testing.assert_array_equal(ea.intl.cats, eb.intl.cats)
            np.testing.assert_array_equal(ea.intl.x, eb.intl.x)
        new = int(np.flatnonzero(b.store.record_id == "intl:77777:1")[0])
        self.assertEqual(int(b.store.cats[new, F.CATEGORICAL.index("competition")]), 0)     # unseen at fit time: unknown code
        # the legacy rule (all rows) renumbers
        self.assertNotEqual(F.GameStore.from_frame(tables["games"]).vocab["competition"],
                            F.GameStore.from_frame(later["games"]).vocab["competition"])

    def test_restricted_vocabulary_over_all_rows_is_the_full_vocabulary(self):
        store = F.GameStore.from_frame(_pool_games())
        same = store.restrict_vocab(np.arange(len(store.player_id)))
        self.assertEqual(same.vocab, store.vocab)
        np.testing.assert_array_equal(same.cats, store.cats)


class ConstantFieldTests(unittest.TestCase):
    def test_constant_and_unobserved_fields(self):
        store = F.GameStore.from_frame(_games())          # "home" is 1 in every game; opp_record_* never observed
        rows = store.rows(7)
        cutoff = F._days(pd.Series([pd.Timestamp("2024-09-30")]))[0]
        static = np.array([[1.0, np.nan], [1.0, np.nan]])
        x = store.continuous(rows, cutoff)[:1].copy()
        home, rec = F.FIELD_NAMES.index("home"), F.FIELD_NAMES.index("opp_record_winpct")
        x[0, home], x[0, rec] = 0.0, 0.7
        legacy = F.Normalizer.fit(store, rows, cutoff, static)
        self.assertGreater(abs(float(legacy.games(x)[0][0, home])), 1e5)                 # the defect: 1/EPS
        robust = F.Normalizer.fit(store, rows, cutoff, static, robust=True)
        z, mask = robust.games(x)
        self.assertAlmostEqual(float(z[0, home]), -1.0, places=4)                        # unit scale
        self.assertFalse(mask[0, rec])                                                   # never observed in training: masked
        sz, smask = robust.static(np.array([[0.0, 5.0]]))
        self.assertAlmostEqual(float(sz[0, 0]), -1.0, places=4)
        self.assertFalse(smask[0, 1])


class SummaryStatisticsTests(unittest.TestCase):
    def _fitted(self, snorm):
        n = F.Normalizer(np.zeros(3, np.float32), np.ones(3, np.float32), np.zeros(2), np.ones(2))
        return FittedModel("tower", {}, {}, {"name": "v10", "blocks": []}, {}, {}, n, True, {}, {}, {}, {}, summary_normalizer=snorm)

    def test_saved_with_the_model_and_restored_on_other_tables(self):
        from fpp.experiments.report import restore_preprocessing
        snorm = F.SummaryNormalizer(np.arange(20, dtype=np.float64), np.ones(20), np.ones(20, bool))
        with tempfile.TemporaryDirectory() as tmp:
            sha = save_fitted_model(Path(tmp) / "m.pt", self._fitted(snorm))
            back = load_fitted_model(Path(tmp) / "m.pt", expected_sha256=sha)
        np.testing.assert_array_equal(back.summary_normalizer.mu, snorm.mu)
        refit = F.SummaryNormalizer(np.zeros(20), np.full(20, 2.0))                      # what other tables would give
        ds = FoldDataset(None, None, back.normalizer, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), set(), summary_normalizer=refit)
        restored = restore_preprocessing(ds, back, foreign=True)
        np.testing.assert_array_equal(restored.summary_normalizer.mu, snorm.mu)
        with self.assertRaisesRegex(ValueError, "summary normalizer"):
            back.check_preprocessing(summary_normalizer=refit)


class PoolTargetFlagTests(unittest.TestCase):
    def test_unresolved_and_invalid_lines_are_not_targets(self):
        games = _pool_games(n_players=2, n_games=6)
        games["appeared"], games["counts_valid"] = True, True
        games.loc[games["record_id"] == "intl:103:1", ["appeared", "minutes"] + list(F.TARGET_COUNTS) + ["pts"]] = [False, 0.0] + [0] * 14
        games.loc[games["record_id"] == "intl:104:1", ["counts_valid", "stl"]] = [False, -1]
        store = F.GameStore.from_frame(games)
        cutoff = F._days(pd.Series([pd.Timestamp("2022-09-30")]))[0]
        norm = F.Normalizer.fit(store, np.arange(len(games)), cutoff, np.zeros((2, len(F.STATIC_CONTINUOUS))))
        targets = set(PoolSampler(store, norm, cutoff_days=cutoff, heldout_players=set(), seed=1).targets.tolist())
        for rec in ("intl:103:1", "intl:104:1"):
            self.assertNotIn(int(np.flatnonzero(store.record_id == rec)[0]), targets)
        self.assertIn(int(np.flatnonzero(store.record_id == "intl:105:1")[0]), targets)


class PoolCacheKeyTests(unittest.TestCase):
    def test_head_initialization_enters_the_key(self):
        base = {"pi_g": torch.tensor(0.7), "rates": torch.tensor([1.0, 2.0])}
        other = {"pi_g": torch.tensor(0.6), "rates": torch.tensor([1.0, 2.0])}
        kw = dict(fold_season=2023, seed=1, fold=FOLD, pretrain_epochs=1, pretrain_examples=10, batch_size=8, lr=1e-3, nodes_train=8)
        self.assertNotEqual(pool_settings(**kw, base_params=base), pool_settings(**kw, base_params=other))
        self.assertEqual(pool_settings(**kw, base_params=base), pool_settings(**kw, base_params=dict(base)))


class VolumeLawConsumerTests(unittest.TestCase):
    """140 makes in 200 three-point attempts, base shapes (10, 10), volume coefficient 0.5 (the review's case: base shapes
    give −5.501, the fitted law −4.034)."""

    def _params(self):
        p = {"makes_alpha": torch.full((1, 3), 10.0, dtype=torch.float64), "makes_beta": torch.full((1, 3), 10.0, dtype=torch.float64),
             "makes_gamma": torch.full((1, 3), 0.5, dtype=torch.float64),
             "makes_center": torch.tensor([[VOLUME_CENTER[k] for k in ("K2", "K3", "Kf")]], dtype=torch.float64)}
        counts = torch.zeros(1, 13, dtype=torch.long)
        counts[0, 2], counts[0, 3] = 200, 140                    # A3, K3 (COUNT_NAMES order)
        return p, counts

    def _law(self):
        a, b = volume_shapes(10.0, 10.0, 200.0, 0.5, VOLUME_CENTER["K3"])
        return float(betabinom.logpmf(140, 200, a, b))

    def test_distillation_makes_term(self):
        from fpp.experiments.distill import makes_logprob_by_shot
        p, counts = self._params()
        self.assertAlmostEqual(float(makes_logprob_by_shot(p, counts)[0, 1]), self._law(), places=8)
        self.assertAlmostEqual(self._law(), -4.034, places=3)
        self.assertAlmostEqual(float(betabinom.logpmf(140, 200, 10.0, 10.0)), -5.501, places=3)    # what the helper gave

    def test_distillation_cross_entropy_uses_the_student_law(self):
        from fpp.experiments.distill import TeacherTargets, shooting_cross_entropy
        p, counts = self._params()
        arrays = {"makes_alpha": np.full((1, 3), 30.0), "makes_beta": np.full((1, 3), 20.0), "split": np.array([0])}
        targets = TeacherTargets(arrays, {"u": np.array([0])}, np.ones(1), 32, 1, True, [])
        ce = float(shooting_cross_entropy(p, counts, targets, np.array([0]), np.array([0]), np.ones(1))[0])
        a, b = volume_shapes(10.0, 10.0, 200.0, 0.5, VOLUME_CENTER["K3"])
        k = np.arange(201)
        q = betabinom.pmf(k, 200, 30.0, 20.0)
        self.assertAlmostEqual(ce, float(-(q / q.sum() * betabinom.logpmf(k, 200, a, b)).sum()), places=6)

    def test_shooting_only_calibration_scorer(self):
        from fpp.calibration import MakesFactorLikelihood
        from fpp.model.torch_likelihood import SeasonBatch
        p, counts = self._params()
        sb = SeasonBatch(torch.ones(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), torch.tensor([30.0], dtype=torch.float64),
                         counts, torch.ones(1, dtype=torch.long))
        lp, _ = MakesFactorLikelihood.log_prob(sb, params=p)
        self.assertAlmostEqual(float(lp[0]), self._law(), places=8)


if __name__ == "__main__":
    unittest.main()
