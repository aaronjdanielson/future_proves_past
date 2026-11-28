"""Review 2026-11-27, findings 1 and 5: new fits default to the class-free v10 schema and date the encoder's target clocks at
a reference opening known at the cutoff; saved v7-v10 runs restore exactly the schema and clock they were trained with."""
import datetime
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fpp.data.calendar import forecast_cutoff, nominal_opening
from fpp.model import features as F
from fpp.model.artifact import FittedModel, load_fitted_model, save_fitted_model
from fpp.model.tower import ReferenceTower
from tests.test_features import _games

BLOCK_UNITS = pd.DataFrame({"recruit_status": ["ranked"], "class": ["RS-Fr"], "prior_league": ["intl"],
                            "dest_ret_min_share": [0.5], "recruit_rank_from_on3": [0.0]})


class DefaultSchemaTests(unittest.TestCase):
    def test_fresh_fit_resolution_is_class_free(self):
        for units in (BLOCK_UNITS, BLOCK_UNITS.drop(columns=["prior_league"]), None):
            fs = F.resolve_schema("auto", None, units)
            self.assertEqual(fs.name, "v10")
            self.assertNotIn("class", fs.static_categorical)          # the after-the-fact RS-Fr label is not read
            self.assertEqual(fs.target_clock, F.NOMINAL_OPENING)
        self.assertEqual(F.resolve_schema("auto", None, BLOCK_UNITS).blocks, F.V9_DEFAULT_BLOCKS)
        # explicit names still resolve as named; v10 named explicitly is the same schema as auto on these tables
        self.assertEqual(F.resolve_schema("v10", None, BLOCK_UNITS), F.resolve_schema("auto", None, BLOCK_UNITS))
        self.assertIn("class", F.resolve_schema("v9", None, BLOCK_UNITS).static_categorical)
        self.assertEqual(F.resolve_schema("v9", None, BLOCK_UNITS).target_clock, F.REALIZED_OPENING)

    def test_recorded_configs_resolve_unchanged(self):
        units_v8 = pd.DataFrame({"recruit_status": ["ranked"]})
        self.assertEqual(F.schema_from_config(None, units_v8).name, "v8")                 # pre-D-065 rule kept
        self.assertEqual(F.schema_from_config({}, pd.DataFrame({"role": ["x"]})).name, "v7")
        for name in ("v7", "v8", "v9", "v10"):
            rec = F.feature_schema(name).describe()
            self.assertNotIn("target_clock", rec)                                         # records of saved runs carry no clock
            fs = F.schema_from_config({"feature_schema": rec}, units_v8)
            self.assertEqual((fs.name, fs.describe(), fs.target_clock), (name, rec, F.REALIZED_OPENING))
        new = F.resolve_schema("auto", None, BLOCK_UNITS).describe()
        self.assertEqual(new["target_clock"], F.NOMINAL_OPENING)
        self.assertEqual(F.schema_from_config({"feature_schema": new}), F.resolve_schema("auto", None, BLOCK_UNITS))

    def test_saved_v7_to_v9_checkpoints_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("v7", "v8", "v9"):
                fs = F.feature_schema(name)
                static_sizes = [3] * len(fs.static_categorical)
                tower = ReferenceTower([4] * len(F.CATEGORICAL), static_sizes, n_fields=len(fs.continuous), n_static=len(fs.static_continuous))
                n = F.Normalizer(np.zeros(len(fs.continuous), np.float32), np.ones(len(fs.continuous), np.float32),
                                 np.zeros(len(fs.static_continuous)), np.ones(len(fs.static_continuous)))
                fitted = FittedModel("tower", {"vocab_sizes": [4] * len(F.CATEGORICAL), "static_sizes": static_sizes, "n_context": 0,
                                               "n_fields": len(fs.continuous), "n_static": len(fs.static_continuous),
                                               "architecture": dict(tower.architecture)},
                                     tower.state_dict(), {**fs.describe(), "missing_game_fields": []}, {}, {}, n, True, {}, {}, {}, {})
                path = Path(tmp) / f"{name}.pt"
                sha = save_fitted_model(path, fitted)
                back = load_fitted_model(path, expected_sha256=sha)
                self.assertEqual(back.schema(), fs)
                self.assertIn("class", back.schema().static_categorical)
                model = back.build_model()                                                # strict load at the recorded widths
                for k, v in tower.state_dict().items():
                    self.assertTrue(torch.equal(model.state_dict()[k], v))
                self.assertIsNone(back.normalizer.observed)                               # legacy normalizer kept as fitted


def _unit(period_start, season=2025):
    return pd.Series({"unit_id": "7:2025:1", "season": season, "period_start": pd.Timestamp(period_start),
                      "dob": pd.Timestamp("2004-03-01"), "age_at_cutoff": 20.6, "minutes": 100.0, "games_played": 10, "starts": 1,
                      "overtime_periods": 0.0, "overtime_known": True, "scheduled_games": 30, **{c: 0 for c in F.TARGET_COUNTS}})


class TargetClockTests(unittest.TestCase):
    def test_nominal_opening_is_a_fixed_date_known_at_the_cutoff(self):
        self.assertEqual(nominal_opening(2025), datetime.date(2024, 11, 10))
        self.assertGreater(nominal_opening(2025), forecast_cutoff(2025))

    def _example(self, schema, period_start):
        store = F.GameStore.from_frame(_games(), dobs=pd.Series({7: pd.Timestamp("2004-03-01")}), schema=schema)
        rows = store.rows(7)
        cutoff = F._days(pd.Series([pd.Timestamp("2024-09-30")]))[0]
        norm = F.Normalizer.fit(store, rows, cutoff, np.zeros((1, len(schema.static_continuous))))
        static = np.zeros(len(schema.static_continuous), dtype=np.float32)
        return F.build_example(_unit(period_start), store=store, normalizer=norm, static=static, static_mask=static > -1,
                               static_cats=np.zeros(len(schema.static_categorical), np.int32), intl_rows=rows, ncaa_rows=rows[:0],
                               cutoff_days=cutoff, direction="-")

    def test_a_postponed_opener_leaves_every_input_unchanged(self):
        """The as-of history is fixed; only the eventual opener moves (1 → 15 November)."""
        fs = F.resolve_schema("v10", (), None)
        a, b = self._example(fs, "2024-11-01"), self._example(fs, "2024-11-15")
        for key in ("x", "mask", "clocks", "evidence", "recency"):
            np.testing.assert_array_equal(getattr(a.intl, key), getattr(b.intl, key))
        np.testing.assert_array_equal(a.time, b.time)
        np.testing.assert_array_equal(a.time_mask, b.time_mask)

    def test_saved_runs_keep_the_realized_opener(self):
        fs = F.feature_schema("v10", ())                                                  # how a saved v10 run restores
        a, b = self._example(fs, "2024-11-01"), self._example(fs, "2024-11-15")
        shift = (b.intl.clocks[:, 0] - a.intl.clocks[:, 0]) * F.YEAR_DAYS
        np.testing.assert_allclose(shift, -14.0, atol=1e-3)                               # the realized clock moves 14 days


if __name__ == "__main__":
    unittest.main()
