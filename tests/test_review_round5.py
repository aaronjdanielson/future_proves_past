"""Review 2026-11-30: international season totals are dated by the later of their tracked and conventional ends and kept
when undated (findings 1-2); the forecast rebuilds a summary-channel run under its recorded preprocessing (finding 3);
``fpp train --target-clock`` (finding 4); one stopping-player set under --max-train-units (finding 5); ``fold-counts``
without a project config directory (finding 6)."""
import dataclasses
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from fpp.data.assemble import SUMMARY_COUNTS, season_summaries_table
from fpp.data.folds import Fold, fold_layout, player_index
from fpp.data.manifests import load_manifest
from fpp.data.tables import read_tables
from fpp.experiments.report import check_rebuild, normalizer_exclusion, row_guard
from fpp.experiments.train import cross_stop_parts, run_arm, stop_player_rule
from fpp.model import features as F
from fpp.model.artifact import canonical_sha256, load_fitted_model, normalizer_sha256, save_fitted_model, summary_normalizer_sha256
from fpp.model.dataset import FOLD_SAFE_PREPROCESSING, FoldDataset
from tests.review4_tables import small_run_kwargs, synthetic_tables, write_synthetic_tables

ROOT = Path(__file__).resolve().parents[1]
_TMP = TABLES = SUMMARY_TABLES = REGISTRATION = None


def _summaries(units: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """International season totals for every player and season 2019-2022 (released 1 July) and a lower-division season
    before the first NCAA season for the players without international history."""
    rng = np.random.default_rng(seed)
    rows = []
    for p, first in units.groupby("player_id")["first_season"].first().items():
        kinds = [("INTL", s, 12, "intl", "06-30") for s in range(2019, 2023)]
        if p % 3 == 0:
            kinds.append(("LOWER", int(first) - 1, -1, "ncaa", "04-30"))
        for level, season, comp, channel, end in kinds:
            gp = int(rng.integers(8, 30)); fga = int(rng.integers(40, 200)); fg3a = int(rng.integers(5, fga // 2 + 6)); fta = int(rng.integers(5, 60))
            fg3a = min(fg3a, fga)
            c = {"GP": gp, "GS": int(rng.integers(0, gp + 1)), "MIN": float(rng.integers(100, 800)), "FGA": fga,
                 "FGM": int(rng.integers(0, fga + 1)), "FG3A": fg3a, "FTA": fta, "FTM": int(rng.integers(0, fta + 1)),
                 "TRB": int(rng.integers(10, 150)), "AST": int(rng.integers(5, 80)), "STL": int(rng.integers(0, 30)),
                 "BLK": int(rng.integers(0, 20)), "TOV": int(rng.integers(5, 50)), "PF": int(rng.integers(10, 60))}
            c["FG3M"] = int(rng.integers(0, min(fg3a, c["FGM"]) + 1))
            c["PTS"] = 2 * (c["FGM"] - c["FG3M"]) + 3 * c["FG3M"] + c["FTM"]
            pe = pd.Timestamp(f"{season}-{end}")
            rows.append({"summary_id": f"S:{level}:{p}:{season}:{comp}", "player_id": int(p), "season": int(season), "level": level,
                         "competition_id": comp, "channel": channel, "period_end": pe, "release_date": pe + pd.Timedelta(days=1),
                         **{k: float(c[k]) for k in SUMMARY_COUNTS}, "league_strength": -1.0 if level == "INTL" else np.nan})
    return pd.DataFrame(rows)


def setUpModule():
    global _TMP, TABLES, SUMMARY_TABLES, REGISTRATION
    _TMP = Path(tempfile.mkdtemp(prefix="fpp_review5_"))
    TABLES = write_synthetic_tables(synthetic_tables(seed=0), _TMP / "tables")
    tables = synthetic_tables(seed=0)
    SUMMARY_TABLES = write_synthetic_tables({**tables, "season_summaries": _summaries(tables["units"])}, _TMP / "tables_summaries")
    REGISTRATION = _TMP / "registration.json"
    REGISTRATION.write_text("{}")


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


def _run(out, **over):
    kw = dict(tables=TABLES, fold_season=2023, arm="A", seed=1, out=out, test_season=2025)
    kw.update(over)
    return run_arm(**small_run_kwargs(**{k: kw.pop(k) for k in list(kw) if k in small_run_kwargs()}), **kw)


# ------------------------------------------------------------------------------------------------------ findings 1-2
class _Stores:
    def __init__(self, intl):
        self._intl = intl

    def college_season_lines(self):
        return None

    def intl_season_totals_uncovered(self):
        return self._intl

    def league_calibration_shifts(self):
        return None


def _intl_totals(*leagues):
    return pd.DataFrame({"player_id": [1] * len(leagues), "season": [2025] * len(leagues), "league_id": list(leagues),
                         "GP": [10] * len(leagues), "MIN": [200.0] * len(leagues), "PTS": [80] * len(leagues)})


NO_GAMES = pd.DataFrame({"source": [], "player_id": [], "season": []})


class InternationalTotalEndTests(unittest.TestCase):
    """An international total ends at the later of its tracked competition end and the conventional 30 June end."""

    def _table(self, leagues, periods, lower=None):
        audit = {}
        out = season_summaries_table(_Stores(_intl_totals(*leagues)), NO_GAMES, lower, periods, audit=audit)
        return out.set_index("competition_id"), audit["season_summaries_intl_end"]

    def test_undated_total_is_kept_with_the_conventional_end(self):
        out, audit = self._table([12], None)
        self.assertEqual(list(out.index), [12])
        self.assertEqual(out.loc[12, "period_end"], pd.Timestamp("2025-06-30"))
        self.assertEqual(out.loc[12, "release_date"], pd.Timestamp("2025-07-01"))
        self.assertEqual(audit["conventional_end_no_tracked_period"], 1)
        # a periods table that dates other competitions only: still kept, still the conventional end
        other = pd.DataFrame({"source": ["intl"], "competition_id": [99], "season": [2025], "end": pd.to_datetime(["2025-05-01"])})
        out, audit = self._table([12], other)
        self.assertEqual(out.loc[12, "release_date"], pd.Timestamp("2025-07-01"))
        self.assertEqual(audit["conventional_end_no_tracked_period"], 1)

    def test_tracked_end_before_the_conventional_end_gives_the_conventional_end(self):
        periods = pd.DataFrame({"source": ["intl"], "competition_id": [11], "season": [2025],
                                "start": pd.to_datetime(["2024-09-15"]), "end": pd.to_datetime(["2025-04-20"])})
        out, audit = self._table([11], periods)
        self.assertEqual(out.loc[11, "period_end"], pd.Timestamp("2025-06-30"))       # partly tracked: not released 21 April
        self.assertEqual(out.loc[11, "release_date"], pd.Timestamp("2025-07-01"))
        self.assertEqual(audit["conventional_end_after_tracked_end"], 1)
        self.assertEqual(audit["tracked_end_after_conventional_end"], 0)

    def test_tracked_end_after_the_conventional_end_is_kept(self):
        # two periods of one competition-season (the latest end counts), and one in another source (ignored)
        periods = pd.DataFrame({"source": ["intl", "intl", "national"], "competition_id": [11, 11, 11], "season": [2025, 2025, 2025],
                                "end": pd.to_datetime(["2025-05-01", "2025-07-20", "2025-09-30"])})
        out, audit = self._table([11], periods)
        self.assertEqual(out.loc[11, "period_end"], pd.Timestamp("2025-07-20"))
        self.assertEqual(out.loc[11, "release_date"], pd.Timestamp("2025-07-21"))
        self.assertEqual(audit["tracked_end_after_conventional_end"], 1)

    def test_mixed_table_and_audit_counts(self):
        periods = pd.DataFrame({"source": ["intl", "intl", "intl"], "competition_id": [11, 12, 13], "season": [2025] * 3,
                                "end": pd.to_datetime(["2025-03-01", "2025-08-15", "2025-06-30"])})
        lower = pd.DataFrame({"player_id": [1], "season": [2024], "GP": [20], "MIN": [500.0], "PTS": [200]})
        audit = {}
        out = season_summaries_table(_Stores(_intl_totals(11, 12, 13, 14)), NO_GAMES, lower, periods, audit=audit)
        ends = dict(zip(zip(out["level"], out["competition_id"]), out["period_end"]))
        self.assertEqual(ends, {("INTL", 11): pd.Timestamp("2025-06-30"), ("INTL", 12): pd.Timestamp("2025-08-15"),
                                ("INTL", 13): pd.Timestamp("2025-06-30"), ("INTL", 14): pd.Timestamp("2025-06-30"),
                                ("LOWER", -1): pd.Timestamp("2024-04-30")})          # college seasons keep 30 April
        self.assertTrue((out["release_date"] == out["period_end"] + pd.Timedelta(days=1)).all())
        self.assertEqual(audit["season_summaries_intl_end"], {"intl_totals": 4, "conventional_end_no_tracked_period": 1,
                                                              "conventional_end_after_tracked_end": 1,
                                                              "tracked_end_after_conventional_end": 1})


# ------------------------------------------------------------------------------------------------------ finding 3
def _forecast_module():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import forecast_2027
    return forecast_2027


class _NoWeights:
    def load_state_dict(self, state):
        return None


class ForecastRestoreTests(unittest.TestCase):
    """scripts/forecast_2027.py restores a summary-channel run from its artifact, or rebuilds it under its recorded rules."""

    @classmethod
    def setUpClass(cls):
        cls.fc = _forecast_module()
        common = dict(tables=SUMMARY_TABLES, deploy=True, test_season=2022, test_registration=REGISTRATION)
        cls.summary_run = _TMP / "deploy_summary"
        _run(cls.summary_run, summary_channel=True, **common)
        cls.plain_run = _TMP / "deploy_plain"
        _run(cls.plain_run, **common)
        cls.tab = read_tables(SUMMARY_TABLES)
        cls.dobs = F.player_dobs(cls.tab)
        cls.units = cls.tab["units"][cls.tab["units"]["season"] == 2023].reset_index(drop=True)

    def _restore(self, payload, run):
        stores_for = self.fc.schema_store_cache(self.tab, self.tab, self.dobs)
        return self.fc.restore_run(payload, run, tab=self.tab, model_tab=self.tab, units=self.units, dobs=self.dobs,
                                   stores_for=stores_for, artifact_stores={}), stores_for

    def test_summary_run_with_summary_statistics_restores_from_the_artifact(self):
        payload = load_manifest(self.summary_run / "run.json")
        fitted = load_fitted_model(self.summary_run / "model_artifact.pt")
        self.assertIsNotNone(fitted.summary_normalizer)
        (store, norm, snorm, static, model, use), _ = self._restore(payload, self.summary_run)
        self.assertTrue(use)
        self.assertEqual(summary_normalizer_sha256(snorm), summary_normalizer_sha256(fitted.summary_normalizer))
        self.assertEqual(normalizer_sha256(norm), normalizer_sha256(fitted.normalizer))
        self.assertEqual(canonical_sha256(store.vocab), canonical_sha256(fitted.vocab))
        for k, v in fitted.state_dict.items():
            self.assertTrue(torch.equal(model.state_dict()[k], v), k)

    def test_older_summary_artifact_is_rebuilt_under_the_recorded_rules(self):
        payload = load_manifest(self.summary_run / "run.json")
        fitted = load_fitted_model(self.summary_run / "model_artifact.pt")
        older = dataclasses.replace(fitted, summary_normalizer=None)          # as written before 2026-11-27
        sha = save_fitted_model(self.summary_run / "model_artifact_older.pt", older)
        payload = {**payload, "artifact": {**payload["artifact"], "path": "model_artifact_older.pt", "sha256": sha}}
        (store, norm, snorm, static, model, use), _ = self._restore(payload, self.summary_run)
        # the rebuilt statistics are the fitted ones: the fold's own vocabulary, the stopping outcomes left out
        self.assertEqual(summary_normalizer_sha256(snorm), summary_normalizer_sha256(fitted.summary_normalizer))
        self.assertEqual(normalizer_sha256(norm), normalizer_sha256(fitted.normalizer))
        self.assertEqual(canonical_sha256(store.vocab), canonical_sha256(fitted.vocab))
        for k, v in fitted.state_dict.items():
            self.assertTrue(torch.equal(model.state_dict()[k], v), k)
        z, mask, cats = static
        fz, fmask, fcats = fitted.unit_static(self.units)
        np.testing.assert_array_equal(np.nan_to_num(z), np.nan_to_num(fz))
        np.testing.assert_array_equal(cats, fcats)
        # the rebuild without the recorded rules (the defect) does not reproduce the fitted statistics
        model_store, _ = self.fc.schema_store_cache(self.tab, self.tab, self.dobs)(F.schema_from_config(payload["config"]), row_guard(payload))
        legacy = FoldDataset.build(self.tab, Fold(2023, "deployment"), model_store, index=player_index(self.tab["games"]),
                                   seed=int(payload["seed"]), k_values=())
        self.assertNotEqual(summary_normalizer_sha256(legacy.summary_normalizer), summary_normalizer_sha256(fitted.summary_normalizer))
        with self.assertRaises(ValueError):
            check_rebuild(payload, self.summary_run, legacy)

    def test_plain_run_restores_from_its_artifact(self):
        payload = load_manifest(self.plain_run / "run.json")
        fitted = load_fitted_model(self.plain_run / "model_artifact.pt")
        (store, norm, snorm, static, model, use), _ = self._restore(payload, self.plain_run)
        self.assertFalse(use)
        self.assertEqual(normalizer_sha256(norm), normalizer_sha256(fitted.normalizer))
        self.assertEqual(canonical_sha256(store.vocab), canonical_sha256(fitted.vocab))

    def test_run_without_artifact_is_rebuilt_as_before(self):
        """A run trained before artifacts and recorded rules: the legacy rebuild, the model store's vocabulary."""
        payload = load_manifest(self.plain_run / "run.json")
        cfg = {k: v for k, v in payload["config"].items() if k != "preprocessing"}
        legacy_payload = {k: v for k, v in payload.items() if k != "artifact"}
        legacy_payload["config"] = cfg
        with mock.patch.object(self.fc, "build_model", lambda *a, **k: _NoWeights()), mock.patch.object(self.fc.torch, "load", lambda *a, **k: {}):
            (store, norm, snorm, static, model, use), stores_for = self._restore(legacy_payload, self.plain_run)
        model_store, input_store = stores_for(F.schema_from_config(cfg), row_guard(legacy_payload))
        self.assertIs(store, input_store)
        before = FoldDataset.build(self.tab, Fold(2023, "deployment"), model_store, index=player_index(self.tab["games"]),
                                   seed=int(payload["seed"]), k_values=(), normalizer_exclusion=normalizer_exclusion(legacy_payload, self.plain_run))
        self.assertEqual(normalizer_sha256(norm), normalizer_sha256(before.normalizer))
        self.assertEqual(summary_normalizer_sha256(snorm), summary_normalizer_sha256(before.summary_normalizer))


# ------------------------------------------------------------------------------------------------------ finding 4
UNITS_V9 = pd.DataFrame(columns=list(F.AUTO_BLOCK_COLUMNS) + ["recruit_status"])


class TargetClockOptionTests(unittest.TestCase):
    def test_default_resolution_is_unchanged(self):
        self.assertEqual(F.resolve_schema("auto", None, UNITS_V9).target_clock, F.NOMINAL_OPENING)
        self.assertEqual(F.resolve_schema("v10", None, UNITS_V9).target_clock, F.NOMINAL_OPENING)
        self.assertEqual(F.resolve_schema("v9", None, UNITS_V9).target_clock, F.REALIZED_OPENING)
        for name in ("auto", "v8", "v9", "v10"):
            self.assertEqual(F.resolve_schema(name, None, UNITS_V9, target_clock=None), F.resolve_schema(name, None, UNITS_V9))

    def test_option_selects_the_realized_clock(self):
        for name in ("auto", "v10"):
            fs = F.resolve_schema(name, None, UNITS_V9, target_clock=F.REALIZED_OPENING)
            self.assertEqual((fs.name, fs.target_clock), ("v10", F.REALIZED_OPENING))
            self.assertEqual(fs.blocks, F.resolve_schema(name, None, UNITS_V9).blocks)
        self.assertEqual(F.resolve_schema("v10", None, UNITS_V9, target_clock=F.NOMINAL_OPENING).target_clock, F.NOMINAL_OPENING)
        with self.assertRaises(ValueError):
            F.resolve_schema("v10", None, UNITS_V9, target_clock="kickoff")

    def _cli(self, *extra):
        from fpp.cli import main
        seen = {}

        def fake_run_arm(**kw):
            seen.update(kw)
            return {"counts": {}, "training": {"epochs_run": 0, "best_stop_nll": 0.0}, "baseline": {"stop_nll": 0.0},
                    "evaluation": {}, "timing": {}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch("fpp.experiments.train.run_arm", fake_run_arm), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = main(["--project", tmp, "train", "--tables", tmp, "--fold", "2023", "--out", str(Path(tmp) / "run"), *extra])
        self.assertEqual(code, 0)
        return seen

    def test_command_line_threads_the_clock(self):
        self.assertIsNone(self._cli()["target_clock"])
        self.assertEqual(self._cli("--target-clock", "realized_opening")["target_clock"], F.REALIZED_OPENING)
        self.assertEqual(self._cli("--target-clock", "nominal_opening")["target_clock"], F.NOMINAL_OPENING)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self._cli("--target-clock", "kickoff")

    def test_runs_record_the_clock(self):
        default = _run(_TMP / "clock_default")
        rec = default["config"]["feature_schema"]
        units = read_tables(TABLES)["units"]
        fs = F.resolve_schema("v10", (), units)
        self.assertEqual(rec, {**fs.describe(), "missing_game_fields": rec["missing_game_fields"]})   # the record of a default fit
        self.assertEqual(rec["target_clock"], F.NOMINAL_OPENING)
        realized = _run(_TMP / "clock_realized", target_clock=F.REALIZED_OPENING)
        rec = realized["config"]["feature_schema"]
        self.assertEqual(rec["target_clock"], F.REALIZED_OPENING)
        self.assertEqual(F.schema_from_config(realized["config"]).target_clock, F.REALIZED_OPENING)
        self.assertEqual(load_fitted_model(_TMP / "clock_realized" / "model_artifact.pt").schema().target_clock, F.REALIZED_OPENING)


# ------------------------------------------------------------------------------------------------------ finding 5
class StopPlayersUnderSubsampleTests(unittest.TestCase):
    """The stopping players are fixed once, before any --max-train-units subsample: the set FoldDataset.build kept out of
    the fitted statistics is the set held out and stopping training."""

    FOLD, PART, PARTS, SEED = 2023, 0, 2, 1

    @classmethod
    def setUpClass(cls):
        tab = read_tables(TABLES)
        units = tab["units"]
        fs = F.resolve_schema("v10", (), units)
        store = F.GameStore.from_frame(tab["games"], dobs=F.player_dobs(tab), schema=fs, row_guard=True)
        test_players = frozenset(units.loc[(units["season"] == 2025) & units["intl_entrant"], "player_id"])
        rule = stop_player_rule(cls.FOLD, cls.PART, cls.PARTS)
        cls.full = FoldDataset.build(tab, Fold(cls.FOLD, "development"), store, test_cohort_players=test_players,
                                     index=player_index(tab["games"]), seed=cls.SEED, k_values=(1, 2, 3),
                                     preprocessing=dict(FOLD_SAFE_PREPROCESSING), stop_players=rule)
        cls.stop = rule(cls.full.train_units)
        cls.heldout_sha = canonical_sha256(sorted(int(p) for p in cls.full.heldout | cls.stop))

    def _check(self, out, payload):
        artifact = load_fitted_model(out / "model_artifact.pt")
        self.assertEqual(artifact.data_policy["heldout_players_sha256"], self.heldout_sha)
        self.assertEqual(payload["config"]["stop_players_held_out_of_pool_and_reconstruction"], len(self.stop))
        self.assertEqual(payload["config"]["cross_stop"]["stop_players"], len(self.stop))
        pl = load_manifest(out / "run.json")
        self.assertTrue(check_rebuild(pl, out, self.full))

    def test_subsampled_run_uses_the_full_stopping_set(self):
        n = 14
        keep = self.full.train_units.sample(n=n, random_state=self.SEED)
        subsample_players = set(keep.loc[keep["season"] == self.FOLD - 1, "player_id"])
        recomputed = cross_stop_parts(subsample_players, self.PARTS)[self.PART]
        self.assertNotEqual(recomputed, self.stop)           # the defect: the subsample's own parts are another set
        out = _TMP / "subsample"
        payload = _run(out, cross_stop=self.PART, cross_stop_folds=self.PARTS, max_train_units=n, seed=self.SEED)
        self._check(out, payload)
        self.assertEqual(payload["config"]["max_train_units"], n)

    def test_full_run_is_unchanged(self):
        out = _TMP / "no_subsample"
        payload = _run(out, cross_stop=self.PART, cross_stop_folds=self.PARTS, seed=self.SEED)
        self._check(out, payload)
        season_players = set(self.full.train_units.loc[self.full.train_units["season"] == self.FOLD - 1, "player_id"])
        self.assertEqual(self.stop, cross_stop_parts(season_players, self.PARTS)[self.PART])     # the rule before the fix


# ------------------------------------------------------------------------------------------------------ finding 6
class FoldCountsWithoutConfigTests(unittest.TestCase):
    def test_packaged_protocol_is_read_without_a_config_directory(self):
        from fpp.cli import PACKAGED_PROTOCOL_PATH, main, read_protocol
        packaged = json.loads(PACKAGED_PROTOCOL_PATH.read_text())
        units = pd.DataFrame({"player_id": [1, 2, 3], "season": [packaged["experiment"]["test_season"]] * 2 + [2020],
                              "intl_entrant": [True, False, True]})
        seen = {}

        def fake_counts(tables, folds, test_cohort_players):
            seen.update(folds=folds, test=test_cohort_players)
            return pd.DataFrame({"season": [f.season for f in folds]})
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "clone"
            project.mkdir()
            self.assertFalse((project / "config").exists())
            self.assertEqual(read_protocol(project), packaged)
            out = Path(tmp) / "counts.json"
            err = io.StringIO()
            with mock.patch("fpp.data.tables.read_tables", lambda path: {"units": units, "manifest": {"tables": {}}}), \
                    mock.patch("fpp.data.folds.fold_counts", fake_counts), redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = main(["--project", str(project), "fold-counts", "--tables", str(Path(tmp) / "tables"), "--out", str(out)])
            self.assertEqual(code, 0, err.getvalue())
            self.assertTrue(out.is_file())
        self.assertEqual(seen["folds"], fold_layout(packaged))
        self.assertEqual(seen["test"], frozenset({1}))

    @unittest.skipUnless((ROOT / "config" / "protocol.json").is_file(), "needs the repository's config/protocol.json")
    def test_project_config_is_preferred(self):
        from fpp.cli import read_protocol
        self.assertEqual(read_protocol(ROOT), json.loads((ROOT / "config" / "protocol.json").read_text()))


if __name__ == "__main__":
    unittest.main()
