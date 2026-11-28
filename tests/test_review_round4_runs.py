"""Review 2026-11-27, end to end on synthetic tables: resumption checks the training contract (finding 8), a second report
cannot overwrite the first (finding 9), infinite scores keep their cohort denominators and serialize (finding 10), a
deployment scores nothing (finding 11), and the optional paths: direction FiLM with pool arms, the strict control's pool,
the comparison checkpoint's own law, the overtime diagnostic and the conditional count mean."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.stats import beta as beta_dist

from fpp.data.manifests import load_manifest, write_manifest
from fpp.experiments.report import _paired, model_parameters, parameter_keys, report_run, simulate_predictive
from fpp.experiments.train import STRATA, run_arm
from fpp.model import conditional_law as CL
from fpp.model.distributions import SeasonParameters
from fpp.model.torch_likelihood import DifferentiableSeasonLikelihood, InterceptOnlySeasonModel, SeasonBatch, expand_parameters
from fpp.serialization import encode_nonfinite
from tests.review4_tables import small_run_kwargs, synthetic_tables, write_synthetic_tables

_TMP = None
TABLES = TABLES_OTHER = None


def setUpModule():
    global _TMP, TABLES, TABLES_OTHER
    _TMP = Path(tempfile.mkdtemp(prefix="fpp_review4_"))
    TABLES = write_synthetic_tables(synthetic_tables(seed=0), _TMP / "tables")
    TABLES_OTHER = write_synthetic_tables(synthetic_tables(seed=1), _TMP / "tables_other")


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


def _run(out, **over):
    kw = dict(tables=TABLES, fold_season=2023, arm="A", seed=1, out=out, test_season=2025)
    kw.update(over)
    return run_arm(**small_run_kwargs(**{k: kw.pop(k) for k in list(kw) if k in small_run_kwargs()}), **kw)


class ResumeContractTests(unittest.TestCase):
    """Finding 8: a checkpoint resumes only under the contract it was written with."""

    @classmethod
    def setUpClass(cls):
        cls.first = _TMP / "resume_A_1"
        _run(cls.first)

    def _copy(self, name, strip_contract=False):
        out = _TMP / name
        out.mkdir()
        if strip_contract:
            ck = torch.load(self.first / "checkpoint_last.pt", weights_only=False)
            ck.pop("resume_contract")
            torch.save(ck, out / "checkpoint_last.pt")
        else:
            shutil.copyfile(self.first / "checkpoint_last.pt", out / "checkpoint_last.pt")
        return out

    def test_changed_arm_and_seed_are_refused(self):
        with self.assertRaisesRegex(ValueError, "different training contract.*arm.*seed"):
            _run(self._copy("resume_AR_97"), arm="AR", seed=97, resume=True)
        self.assertFalse((_TMP / "resume_AR_97" / "run.json").exists())

    def test_changed_fold_or_tables_are_refused(self):
        with self.assertRaisesRegex(ValueError, "different training contract.*tables_payload_sha256"):
            _run(self._copy("resume_other_tables"), tables=TABLES_OTHER, resume=True)
        with self.assertRaisesRegex(ValueError, "different training contract.*fold"):
            _run(self._copy("resume_other_fold"), fold_season=2022, resume=True)

    def test_a_larger_epoch_limit_is_allowed(self):
        payload = _run(self._copy("resume_more_epochs"), epochs=2, resume=True)
        self.assertEqual(payload["config"]["resume"], {"resumed_after_epoch": 1, "verification": "contract matched"})
        self.assertEqual(payload["training"]["epochs_run"], 2)

    def test_a_checkpoint_without_contract_is_resumed_as_unverified(self):
        payload = _run(self._copy("resume_legacy", strip_contract=True), resume=True)
        self.assertTrue(payload["config"]["resume"]["verification"].startswith("unverified"))


class ReportOutputTests(unittest.TestCase):
    """Finding 9 (and the overtime diagnostic): a failed second report preserves the first byte for byte."""

    @classmethod
    def setUpClass(cls):
        cls.run_dir = _TMP / "report_run"
        _run(cls.run_dir)
        cls.report = report_run(run=cls.run_dir, tables=TABLES, draws=1, n_rescore=2)

    def test_second_report_preserves_both_files(self):
        before = {n: (self.run_dir / n).read_bytes() for n in ("per_player_predictions.csv", "report.json")}
        with self.assertRaises(FileExistsError):
            report_run(run=self.run_dir, tables=TABLES, draws=2, n_rescore=2)
        self.assertEqual({n: (self.run_dir / n).read_bytes() for n in before}, before)
        self.assertEqual([p.name for p in self.run_dir.iterdir() if p.name.startswith(".report_staging")], [])

    def test_publication_never_mixes_two_reports(self):
        from fpp.experiments.report import _publish_report
        out = _TMP / "publish_only_json"
        out.mkdir()
        write_manifest(out / "report.json", {"kind": "earlier"})
        original = (out / "report.json").read_bytes()
        with self.assertRaises(FileExistsError):
            _publish_report(out, pd.DataFrame({"a": [1]}), {"kind": "later"})
        self.assertFalse((out / "per_player_predictions.csv").exists())
        self.assertEqual((out / "report.json").read_bytes(), original)

    def test_report_names_its_cohort_definition_and_keeps_denominators(self):
        self.assertIn("unresolved periods included", self.report["population"]["cohort_definition"]["definition"])
        paired = self.report["paired_vs_baseline"]["all"]
        self.assertEqual((paired["n"], paired["n_finite"], paired["zero_probability_this"]), (len(pd.read_csv(self.run_dir / "per_unit.csv")),) * 2 + (0,))
        self.assertEqual(self.report["summary"]["zero_probability_units"], 0)

    def test_overtime_diagnostic_is_the_conditioned_score(self):
        per_unit = pd.read_csv(self.run_dir / "per_unit.csv").set_index("unit_id")
        rows = self.report["numerical"]["reference_rescoring"]["rows"]
        self.assertTrue(rows)
        for r in rows:
            self.assertAlmostEqual(r["torch_conditioned_on_observed_overtime"], -per_unit.loc[r["unit_id"], "nll_tower_conditioned_overtime"], places=6)
        self.assertTrue(any(abs(r["torch_conditioned_on_observed_overtime"] - r["torch_marginalized"]) > 1e-9 for r in rows))


class InfiniteScoreTests(unittest.TestCase):
    """Finding 10: the review's two-row fixture."""

    def test_paired_result_keeps_the_denominator(self):
        nll, compare = np.array([1.0, np.inf]), np.array([2.0, 3.0])
        masks = {k: np.ones(2, bool) for k in STRATA}
        with np.errstate(invalid="ignore"):
            out = _paired(compare - nll, masks, nll, compare)["all"]
        self.assertEqual((out["n"], out["n_finite"], out["zero_probability_this"], out["zero_probability_compare"]), (2, 1, 1, 0))
        self.assertEqual(out["mean"], -np.inf)
        self.assertEqual(out["share_improved"], 0.5)
        self.assertEqual(out["mean_finite_rows"], 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            write_manifest(Path(tmp) / "r.json", encode_nonfinite({"paired": out}))
            back = load_manifest(Path(tmp) / "r.json")["paired"]
        self.assertEqual((back["mean"], back["se"]), ("-inf", "nan"))

    def test_both_infinite_is_undefined(self):
        masks = {k: np.ones(2, bool) for k in STRATA}
        with np.errstate(invalid="ignore"):
            out = _paired(np.array([np.inf, -np.inf]), masks)["all"]
        self.assertTrue(np.isnan(out["mean"]))

    def test_run_manifest_holds_an_infinite_aggregate(self):
        payload = {"evaluation": {"all": {"nll_tower": float("inf"), "gain_vs_baseline": float("-inf"), "n": 2}},
                   "training": {"curve": [{"stop_nll": np.float64("inf")}]}}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_manifest(Path(tmp) / "raw.json", payload)                     # strict JSON refuses a bare inf
            write_manifest(Path(tmp) / "run.json", encode_nonfinite(payload))
            back = load_manifest(Path(tmp) / "run.json")
        self.assertEqual(back["evaluation"]["all"]["nll_tower"], "+inf")
        self.assertEqual(back["training"]["curve"][0]["stop_nll"], "+inf")
        self.assertEqual(back["evaluation"]["all"]["n"], 2)


class DeploymentRunTests(unittest.TestCase):
    """Finding 11: a deployment replayed on tables that carry the target season's labels scores nothing and keeps its
    membership."""

    def test_replay_with_target_labels(self):
        registration = _TMP / "registration.json"
        registration.write_text("{}")
        without = write_synthetic_tables(synthetic_tables(label_seasons=range(2019, 2023)), _TMP / "tables_deploy_without")
        runs = {}
        for name, tables in (("without", without), ("with", TABLES)):
            payload = _run(_TMP / f"deploy_{name}", tables=tables, deploy=True, test_season=2022, test_registration=registration)
            artifact = torch.load(_TMP / f"deploy_{name}" / "model_artifact.pt", weights_only=False)
            runs[name] = (payload, artifact)
            self.assertEqual(payload["counts"]["eval_units"], 0)
            self.assertEqual(len(pd.read_csv(_TMP / f"deploy_{name}" / "per_unit.csv")), 0)
        (pa, aa), (pb, ab) = runs["without"], runs["with"]
        self.assertEqual(aa["data_policy"]["heldout_players_sha256"], ab["data_policy"]["heldout_players_sha256"])
        self.assertEqual(pa["counts"]["train_forward"], pb["counts"]["train_forward"])
        self.assertEqual(pa["counts"]["stop_units"], pb["counts"]["stop_units"])


class PoolArmTests(unittest.TestCase):
    def test_direction_film_is_refused_with_pool_arms(self):
        for arm in ("B", "C", "C_shuf"):
            with self.assertRaisesRegex(ValueError, "direction_film"):
                run_arm(tables="no_tables", fold_season=2023, arm=arm, seed=1, out=_TMP / "never", direction_film=True)
        from fpp.model.tower import ReferenceTower
        from fpp.model import features as F
        tower = ReferenceTower([3] * len(F.CATEGORICAL), [3] * 4, n_context=14, direction_film=True)
        with self.assertRaisesRegex(ValueError, "direction"):
            tower.translator(torch.zeros(1, 32), torch.zeros(1, 32), {"static": torch.zeros(1, 12)})

    def test_strict_pool_holds_out_the_stopping_players(self):
        payload = _run(_TMP / "strict_B", arm="B", exclude_post_first_season_logs=True, pretrain_epochs=1, pretrain_examples=16,
                       pretrained_dir=_TMP / "pretrained")
        units = synthetic_tables(seed=0)["units"]
        stop = set(units.loc[(units["season"] == 2022) & units["likelihood_eligible"], "player_id"])
        cohort = set(units.loc[(units["season"] == 2023) & units["intl_entrant"] & units["likelihood_eligible"], "player_id"])
        self.assertEqual(payload["config"]["pretraining"]["contract"]["heldout_players"], len(stop | cohort))
        self.assertTrue(stop)


class ComparisonLawTests(unittest.TestCase):
    """A comparison checkpoint with a law the primary lacks keeps its own parameters in predictive sampling."""

    def test_comparator_parameters_and_sampling(self):
        from fpp.data.folds import Fold
        from fpp.model import features as F
        from fpp.model.dataset import FoldDataset
        from fpp.model.tower import ReferenceTower
        tables = synthetic_tables()
        store = F.GameStore.from_frame(tables["games"], schema=F.feature_schema("v10", ()))
        ds = FoldDataset.build(tables, Fold(2023, "development"), store)
        examples = ds.evaluation_examples()
        sizes = ([len(store.vocab[c]) for c in F.CATEGORICAL], [len(v) for v in ds.static_vocab.values()])
        kw = dict(n_fields=len(store.schema.field_names), n_static=len(store.schema.static_continuous), width=8, hidden=8)
        plain, volume = ReferenceTower(*sizes, **kw), ReferenceTower(*sizes, volume_law=True, **kw)
        with torch.no_grad():
            volume.heads.makes_gamma.fill_(1.5)
        self.assertNotIn("makes_gamma", parameter_keys(plain))
        self.assertIn("makes_gamma", parameter_keys(volume))
        p = model_parameters(volume, examples, 64)
        self.assertIn("makes_gamma", p)
        schedules = ds.eval_units["scheduled_games"].to_numpy()
        full = simulate_predictive(p, schedules, 20, seed=7)
        again = simulate_predictive(model_parameters(volume, examples, 64), schedules, 20, seed=7)   # either role, same draws
        self.assertEqual(full, again)
        base_only = simulate_predictive({k: v for k, v in p.items() if k in parameter_keys(plain)}, schedules, 20, seed=7)
        self.assertNotEqual(full[0]["fg3m"], base_only[0]["fg3m"])                     # the law changes the simulated makes


RECORDED = 120.0      # 12 minutes per game over 10 games: a minutes share of 0.3, away from the law's reference point 0.5


class ConditionalCountMeanTests(unittest.TestCase):
    """Under the conditional law the per-40 rates depend on latent minutes: the count mean integrates rate × exposure."""

    def _setup(self, rate_coefficients):
        lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=32)
        c = {k: v.detach().clone() for k, v in expand_parameters(InterceptOnlySeasonModel(SeasonParameters()).constrained(), 1).items()}
        for name, shape in CL.SHAPES.items():
            c[name] = torch.zeros((1, *shape), dtype=torch.float64)
        c["cond_rates"][0] = torch.as_tensor(rate_coefficients, dtype=torch.float64)
        sb = SeasonBatch(torch.tensor([10]), torch.tensor([4]), torch.tensor([RECORDED], dtype=torch.float64),
                         torch.zeros(1, 13, dtype=torch.long), torch.tensor([30]), torch.tensor([0]), torch.tensor([True]))
        return lik, c, sb

    def test_zero_dependence_is_rate_times_expected_exposure(self):
        lik, c, sb = self._setup(np.zeros((CL.N_RATES, CL.RATE_FEATURES)))
        with torch.no_grad():
            e = lik.expected_counts_given_opportunity(sb, params=c)
            latent = lik.latent_minutes_given_opportunity(sb, params=c)
        np.testing.assert_allclose(e[0].numpy(), (c["rates"][0] * latent[0] / 40.0).numpy(), rtol=1e-6)

    def test_dependence_is_integrated_over_latent_minutes(self):
        coef = np.tile(np.array([2.0, -1.0, 1.5, 0.5]), (CL.N_RATES, 1)) * np.linspace(0.2, 1.0, CL.N_RATES)[:, None]
        lik, c, sb = self._setup(coef)
        with torch.no_grad():
            e = lik.expected_counts_given_opportunity(sb, params=c)[0].numpy()
            latent = float(lik.latent_minutes_given_opportunity(sb, params=c)[0])
        # Reference: overtime observed (0), so M* = 400 u with u ~ Beta(alpha_m, beta_m) on the recording cell, plus the atom.
        maximum = 400.0
        lo, hi = lik.kernel.cell(RECORDED, maximum)
        a, b, pi_m = float(c["alpha_m"][0]), float(c["beta_m"][0]), float(c["pi_m"][0])
        atom = bool(lik.kernel.probability(RECORDED, maximum, maximum))

        def f(m, r):
            share = m / maximum
            hats = [max(0.0, 1.0 - abs(min(max(share, 0.0), 1.0) - k) / CL.HAT_HALF_WIDTH) for k in CL.KNOTS]
            return (m / 40.0) * float(c["rates"][0, r]) * np.exp(CL.SHIFT_BOUND * np.tanh(np.dot(coef[r], hats) / CL.SHIFT_BOUND))

        dens = lambda u: beta_dist.pdf(u, a, b)                                          # noqa: E731
        denom = (1 - pi_m) * quad(dens, lo / maximum, hi / maximum, epsabs=0, epsrel=1e-11)[0] + (pi_m if atom else 0.0)
        for r in range(CL.N_RATES):
            num = (1 - pi_m) * quad(lambda u: f(maximum * u, r) * dens(u), lo / maximum, hi / maximum, epsabs=0, epsrel=1e-11)[0]
            num += pi_m * f(maximum, r) if atom else 0.0
            self.assertAlmostEqual(e[r] / (num / denom), 1.0, places=6)
        plugin = c["rates"][0].numpy() * latent / 40.0                                  # the report's former "exact" mean
        self.assertGreater(float(np.abs(e / plugin - 1.0).max()), 0.1)                   # unshifted rate: far from the mean


if __name__ == "__main__":
    unittest.main()
