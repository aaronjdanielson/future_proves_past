"""Scripts that rebuild a run from its tables (bayes_export, teacher_rules, the destination grid, per-unit forecasts) must
use the run's recorded preprocessing rules (2026-11-27). A rebuild under the legacy rules reproduces the saved scores of a
new run to ~1e-4, inside the export's tolerance, so the exact artifact check is what catches it."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from fpp.data.folds import Fold, player_index
from fpp.data.manifests import load_manifest
from fpp.data.tables import read_tables
from fpp.experiments.report import check_rebuild, normalizer_exclusion, rebuild_key, rebuild_rules, row_guard
from fpp.experiments.train import run_arm
from fpp.model import features as F
from fpp.model.dataset import FoldDataset
from tests.review4_tables import small_run_kwargs, synthetic_tables, write_synthetic_tables

_TMP = TABLES = None


def setUpModule():
    global _TMP, TABLES
    _TMP = Path(tempfile.mkdtemp(prefix="fpp_rebuild_"))
    TABLES = write_synthetic_tables(synthetic_tables(seed=0), _TMP / "tables")


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


def _rebuild(run: Path, rules: dict):
    pl = load_manifest(run / "run.json")
    tab = read_tables(TABLES)
    fs = F.schema_from_config(pl["config"], tab["units"])
    store = F.GameStore.from_frame(tab["games"], dobs=F.player_dobs(tab), schema=fs, row_guard=row_guard(pl))
    units = tab["units"]
    test_players = frozenset(units.loc[(units["season"] == int(pl["config"]["protocol_test_season"])) & units["intl_entrant"], "player_id"])
    strict = str(pl["config"].get("post_first_season_logs", "included")).startswith("excluded")
    ds = FoldDataset.build(tab, Fold(int(pl["fold"]), "development"), store, test_cohort_players=test_players, index=player_index(tab["games"]), seed=int(pl["seed"]), k_values=(),
                           exclude_post_first_season=strict, label_scope=pl["config"].get("label_scope", "all"),
                           normalizer_exclusion=normalizer_exclusion(pl, run), **rules)
    return pl, ds


class RebuildRulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {}
        for arm, lam, strict, name in (("AR", 1.0, False, "with"), ("A", 0.0, True, "without")):
            out = _TMP / name
            run_arm(**small_run_kwargs(), tables=TABLES, fold_season=2023, arm=arm, lambda_plus=lam, seed=20260901, out=out,
                    test_season=2025, exclude_post_first_season_logs=strict, cross_stop=0, cross_stop_folds=5)
            cls.runs[name] = out

    def test_recorded_rules_reproduce_the_artifact_exactly(self):
        for name, run in self.runs.items():
            pl = load_manifest(run / "run.json")
            pl_, ds = _rebuild(run, rebuild_rules(pl))
            self.assertTrue(check_rebuild(pl_, run, ds), name)

    def test_legacy_rules_are_refused(self):
        for name, run in self.runs.items():
            pl, ds = _rebuild(run, {})
            with self.assertRaises(ValueError, msg=name):
                check_rebuild(pl, run, ds)

    def test_key_separates_stopping_parts_and_legacy_runs(self):
        pl = load_manifest(self.runs["with"] / "run.json")
        other = {**pl, "config": {**pl["config"], "cross_stop": {**pl["config"]["cross_stop"], "stopping_half": 1}}}
        legacy = {**pl, "config": {k: v for k, v in pl["config"].items() if k != "preprocessing"}}
        self.assertNotEqual(rebuild_key(pl), rebuild_key(other))
        self.assertEqual(rebuild_key(legacy), (None,))
        self.assertEqual(rebuild_rules(legacy), {"preprocessing": None, "stop_players": None})
        hash(rebuild_key(pl))


if __name__ == "__main__":
    unittest.main()
