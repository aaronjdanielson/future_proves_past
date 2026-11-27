"""Fold report for a finished arm run (D-028).

Reads a run directory (``run.json``, ``per_unit.csv``, ``tower_state.pt``),
rebuilds the fold's evaluation examples from the verified tables, and
reports what a model comparison needs:

* population — training counts by task and the held-out cohorts;
* the primary paired comparison — per-player NLL difference of a second
  run on the same fold (e.g. the aggregated baseline) minus this run, with
  standard errors by cohort;
* the forecast definition — the realized-schedule scenario label carried
  in the run configuration;
* likelihood decomposition — participation hurdle, starts, and the rest,
  with and without the provider-consistent zero-appearance labels;
* supporting performance — games, minutes, and points absolute errors of
  the predictive mean, 90% interval coverage, and participation calibration
  (reliability by decile, Brier score), from draws of the fitted season
  distribution;
* numerical validation — SciPy reference rescoring of random units and of
  the largest disagreements, plus the quadrature and kernel-sensitivity
  diagnostics recorded by the run;
* reproducibility — table digests, configuration, checkpoint hash, seed.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.folds import Fold, player_index
from ..model import conditional_law as CL
from ..data.manifests import file_sha256, load_manifest, write_manifest
from ..data.tables import read_tables
from ..model import features as F
from ..model.baseline import AggregateBaseline
from ..model.dataset import FoldDataset, cohort_masks
from ..model.distributions import SeasonParameters
from ..model.likelihood import SeasonModel, SeasonOutcome
from ..model.production import COUNT_NAMES, MAKE_ATTEMPTS, RATE_NAMES, ProductionParameters
from ..model.torch_likelihood import DifferentiableSeasonLikelihood
from ..model.tower import ReferenceTower
from .train import STRATA, _batches, _score, history_cohort_summary, season_batch, stop_player_rule

ASSUMED_ZERO = FoldDataset.ASSUMED_ZERO


def source_digests() -> dict:
    """sha256 of every package source file, for the reproducibility block (the project is not a git repository)."""
    root = Path(__file__).resolve().parents[1]
    return {str(p.relative_to(root.parent)): file_sha256(p) for p in sorted(root.rglob("*.py"))}


def makes_shapes_at(params: dict, j: int, attempts):
    """Beta-binomial shapes of shot type j at the given attempts: the heads' shapes, moved by the volume-aware law when the
    run has one (D-130). Tensors or arrays in, the same kind out."""
    al, be = params["makes_alpha"][:, j], params["makes_beta"][:, j]
    if "makes_gamma" not in params:
        return al, be
    from ..model.torch_likelihood import volume_makes
    t = lambda v: torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v, dtype=torch.float64)   # noqa: E731
    a2, b2 = volume_makes(t(al), t(be), t(attempts), t(params["makes_gamma"][:, j]), t(params["makes_center"][:, j]))
    return (a2, b2) if torch.is_tensor(al) else (a2.numpy(), b2.numpy())


def row_parameters(params: dict, i: int) -> SeasonParameters:
    """SeasonParameters for row i of a per-row parameter dict (for the SciPy reference and sampler)."""
    g = lambda k: float(params[k][i])  # noqa: E731
    prod = ProductionParameters(
        rates=dict(zip(RATE_NAMES, params["rates"][i].tolist())),
        dispersions=dict(zip(RATE_NAMES, params["dispersions"][i].tolist())),
        makes_alpha=dict(zip(MAKE_ATTEMPTS, params["makes_alpha"][i].tolist())),
        makes_beta=dict(zip(MAKE_ATTEMPTS, params["makes_beta"][i].tolist())),
        **({"makes_gamma": dict(zip(MAKE_ATTEMPTS, params["makes_gamma"][i].tolist())),
            "makes_center": dict(zip(MAKE_ATTEMPTS, params["makes_center"][i].tolist()))} if "makes_gamma" in params else {}),
        **({"rate_gamma": dict(zip(RATE_NAMES, params["rate_gamma"][i].tolist()))} if "rate_gamma" in params else {}))   # D-147
    link = ({"minutes_link_games": float(params["minutes_link"][i][0]), "minutes_link_starts": float(params["minutes_link"][i][1])}
            if "minutes_link" in params else {})                                                                       # D-147
    if "cond_starts" in params:                                                                                        # D-147 amendment
        link = {"starts_conditional": np.asarray(params["cond_starts"][i], dtype=float).tolist(),
                "minutes_conditional": np.asarray(params["cond_minutes"][i], dtype=float).tolist()}
        prod = dataclasses.replace(prod, rates_conditional=dict(zip(RATE_NAMES, np.asarray(params["cond_rates"][i], dtype=float).tolist())))
    return SeasonParameters(participation_probability=g("pi_g"), games_alpha=g("alpha_g"), games_beta=g("beta_g"),
                            starts_alpha=g("alpha_j"), starts_beta=g("beta_j"), overtime_rate_per_game=g("nu"),
                            minutes_alpha=g("alpha_m"), minutes_beta=g("beta_m"), minutes_max_probability=g("pi_m"),
                            production=prod, **link)


BASE_PARAM_KEYS = ("pi_g", "alpha_g", "beta_g", "alpha_j", "beta_j", "nu", "alpha_m", "beta_m", "pi_m",
                   "rates", "dispersions", "makes_alpha", "makes_beta")


def parameter_keys(model) -> tuple:
    """The per-row parameters a model's season law uses, from ITS OWN architecture (review 2026-11-27): a comparison
    checkpoint with the volume-aware (D-130), linked or conditional (D-147) law keeps its extra parameters in sampling."""
    arch = getattr(model, "architecture", {}) or {}
    keys = BASE_PARAM_KEYS
    if arch.get("volume_law"):
        keys += ("makes_gamma", "makes_center")
    if arch.get("linked_law"):
        keys += ("minutes_link", "rate_gamma")
    if arch.get("conditional_law"):
        keys += tuple(CL.SHAPES)
    return keys


def model_parameters(model, examples, batch_size: int, keys: tuple | None = None) -> dict:
    """Per-row parameters [N, ...] of ``model`` on ``examples`` (numpy), for the model's own ``parameter_keys``."""
    keys = parameter_keys(model) if keys is None else keys
    out = {k: [] for k in keys}
    with torch.no_grad():
        for group in _batches(examples, batch_size, None):
            p = model(F.collate(group))
            for k in keys:
                out[k].append(p[k].detach())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


PREDICTIVE_KEYS = ("games", "minutes", "points", "fg2a", "fg2m", "fg3a", "fg3m")


def simulate_predictive(params: dict, schedules, draws: int, seed: int):
    """Predictive mean and 90% interval per unit from ``draws`` simulated seasons of each row's fitted law (the season
    law the parameters describe, every optional factor included). Returns (mean, lo, hi) dicts of lists by quantity."""
    rr = np.random.default_rng(seed)
    pred = {k: [] for k in PREDICTIVE_KEYS}
    lo = {k: [] for k in pred}
    hi = {k: [] for k in pred}
    for i in range(len(schedules)):
        sm = SeasonModel(row_parameters(params, i))
        samples = [sm.sample(int(schedules[i]), rr) for _ in range(draws)]
        for k, values in (("games", [s.games for s in samples]), ("minutes", [s.recorded_minutes for s in samples]),
                          ("points", [s.points for s in samples]), ("fg2a", [s.counts["A2"] for s in samples]), ("fg2m", [s.counts["K2"] for s in samples]),
                          ("fg3a", [s.counts["A3"] for s in samples]), ("fg3m", [s.counts["K3"] for s in samples])):
            arr = np.asarray(values, dtype=float)
            pred[k].append(arr.mean())
            lo[k].append(np.quantile(arr, 0.05))
            hi[k].append(np.quantile(arr, 0.95))
    return pred, lo, hi


def reliability(prob: np.ndarray, outcome: np.ndarray, bins: int = 10) -> dict:
    """Calibration of a probability forecast: mean predicted vs observed rate by quantile bin, and the Brier score."""
    order = np.argsort(prob)
    rows = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            rows.append({"n": int(len(chunk)), "predicted": float(prob[chunk].mean()), "observed": float(outcome[chunk].mean())})
    return {"bins": rows, "brier": float(np.mean((prob - outcome) ** 2)), "base_rate": float(outcome.mean())}


def interval_coverage(lo: np.ndarray, hi: np.ndarray, observed: np.ndarray) -> float:
    return float(np.mean((observed >= lo) & (observed <= hi)))


def _paired(delta: np.ndarray, masks: dict, nll_this: np.ndarray | None = None, nll_other: np.ndarray | None = None) -> dict:
    """Paired differences (other − this, positive favours this run) per cohort over EVERY unit of the cohort (review
    2026-11-27, finding 10): an infinite score — the observed season given zero probability — keeps its row, so the mean
    is ±inf (written "+inf"/"-inf") and an inf − inf row makes it undefined ("nan"), never a finite mean over fewer
    players. Each model's zero-probability and invalid rows are counted; the finite-row statistics are reported
    separately under explicit names."""
    out = {}
    delta = np.asarray(delta, dtype=float)
    for name in ["all"] + STRATA:
        m = np.ones(len(delta), dtype=bool) if name == "all" else np.asarray(masks[name], dtype=bool)
        d = delta[m]
        n = int(m.sum())
        fin = np.isfinite(d)
        nf = int(fin.sum())
        with np.errstate(invalid="ignore"):
            entry = {"n": n, "mean": float(d.mean()) if n else None,
                     "se": (float(d.std(ddof=1) / math.sqrt(n)) if fin.all() else float("nan")) if n > 1 else None,
                     "share_improved": (float((d > 0).mean()) if not np.isnan(d).any() else float("nan")) if n else None,
                     "n_finite": nf, "n_undefined": int(np.isnan(d).sum()),
                     "mean_finite_rows": float(d[fin].mean()) if nf else None,
                     "se_finite_rows": float(d[fin].std(ddof=1) / math.sqrt(nf)) if nf > 1 else None,
                     "share_improved_finite_rows": float((d[fin] > 0).mean()) if nf else None}
        for tag, x in (("this", nll_this), ("compare", nll_other)):
            if x is not None:
                xs = np.asarray(x, dtype=float)[m]
                entry[f"zero_probability_{tag}"] = int(np.isposinf(xs).sum())
                entry[f"invalid_{tag}"] = int((np.isnan(xs) | np.isneginf(xs)).sum())
        out[name] = entry
    return out


SHOOTING = (("K2", "A2"), ("K3", "A3"), ("Kf", "Af"))
RATE_FAMILIES = {"attempts": ("A2", "A3", "Af"), "rebounds": ("ORB", "DRB"), "assists": ("AST",), "turnovers": ("TOV",),
                 "steals_blocks": ("STL", "BLK"), "fouls": ("PF",)}
TRUNCATED_FAMILIES = {"fouls": ProductionParameters().foul_limit_per_game}     # family -> upper cap per game (D-095)


def truncated_nb_mean(mean, dispersion, upper) -> np.ndarray:
    """E[Y | Y <= upper] for a negative binomial with this mean and size (vectorized; D-095), using
    k·NB(k; r, p) = mean·NB(k − 1; r + 1, p) with p = r / (r + mean). The untruncated limit is ``mean``."""
    from scipy.stats import nbinom
    mean, r, upper = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(dispersion, dtype=float),
                                         np.asarray(upper, dtype=float))
    p = r / (r + mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mean * nbinom.cdf(upper - 1, r + 1, p) / nbinom.cdf(upper, r, p)
    return np.where(mean == 0, 0.0, out)


def component_diagnostics(lik, examples, model, params_all, units, masks, *, batch_size: int, min_minutes: float = 40.0,
                          cohorts_only: bool = False) -> dict:
    """Declared component diagnostics: exact opportunity / production decomposition of the marginal
    score, makes-given-attempts terms, shooting proportions with attempts as evidence, per-40-minute
    rates (per-minute denominators; possessions and available rebounds are not observed per player),
    assists and turnovers individually and as a ratio, and the conditional expectation of counts at the
    observed exposure (a labeled diagnostic, never a forecast input)."""
    from ..model.torch_likelihood import beta_binomial_logpmf
    from scipy.stats import betabinom
    idx = {n: i for i, n in enumerate(COUNT_NAMES)}
    total, opp, makes, latent, expected = [], [], [], [], []
    minute_dependent = False
    with torch.no_grad():
        for group in _batches(examples, batch_size, None):
            batch = F.collate(group)
            sb = season_batch(batch)
            sb_m = sb.__class__(sb.games, sb.starts, sb.recorded_minutes, sb.counts, sb.schedule, None, None)
            p = model(batch)
            t, _ = lik.log_prob(sb_m, params=p)
            o = lik.log_prob_opportunity(sb_m, params=p)
            m = torch.zeros_like(t)
            for j, (make, attempt) in enumerate(SHOOTING):
                al, be = makes_shapes_at(p, j, sb.counts[:, idx[attempt]])
                m = m + beta_binomial_logpmf(sb.counts[:, idx[make]], sb.counts[:, idx[attempt]], al, be)
            total.append(t); opp.append(o); makes.append(m)
            lat = lik.latent_minutes_given_opportunity(sb_m, params=p)
            latent.append(lat)
            if not cohorts_only and ("rate_gamma" in p or "cond_rates" in p):
                # Review 2026-11-27: under the linked and conditional laws the per-40 rates move with the latent minutes, so
                # the conditional count mean integrates rate × exposure over them instead of multiplying at E[M*].
                minute_dependent = True
                expected.append(lik.expected_counts_given_opportunity(sb_m, params=p))
            else:
                expected.append(p["rates"].detach().to(torch.float64) * (lat / 40.0)[:, None])
    total, opp, makes, latent = (torch.cat(x).numpy() for x in (total, opp, makes, latent))
    expected = torch.cat(expected).numpy()          # [N, R] E[count_r | G, J, M, x] (exact under every law)
    finite = np.isfinite(total) & np.isfinite(opp)
    production_given = total - opp
    volume_other = production_given - makes            # attempts and non-shooting counts given opportunity
    by_cohort = {}
    for name in ["all"] + STRATA:
        mk = finite & (np.ones(len(total), bool) if name == "all" else masks[name])
        n = int(mk.sum())
        entry = {"n": n, "nll_total": float(-total[mk].mean()) if n else None,
                 "nll_opportunity": float(-opp[mk].mean()) if n else None,
                 "nll_production_given_opportunity": float(-production_given[mk].mean()) if n else None,
                 "nll_makes_given_attempts": float(-makes[mk].mean()) if n else None,
                 "nll_attempts_and_other_given_opportunity": float(-volume_other[mk].mean()) if n else None}
        if n:
            entry["sum_check_abs"] = abs(entry["nll_opportunity"] + entry["nll_production_given_opportunity"] - entry["nll_total"])
        by_cohort[name] = entry
    if cohorts_only:
        return {"by_cohort": by_cohort, "per_unit": {"total": total, "opportunity": opp, "production_given_opportunity": production_given}}
    if params_all is None:
        raise ValueError("Full diagnostics need the per-row parameters")
    # Shooting: proportions weighted by attempts, and PIT of makes under the fitted beta-binomial.
    counts = units[F.TARGET_COUNTS].values.astype(float)
    shooting = {}
    rng = np.random.default_rng(0)
    for j, (make, attempt) in enumerate(SHOOTING):
        k, a = counts[:, idx[make]], counts[:, idx[attempt]]
        alpha, beta = (np.asarray(v) for v in makes_shapes_at(params_all, j, a))      # at the realized attempts (D-130)
        q = alpha / (alpha + beta)
        has = a > 0
        pit = np.full(len(k), np.nan)
        lo = betabinom.cdf(k[has] - 1, a[has], alpha[has], beta[has])
        hi = betabinom.cdf(k[has], a[has], alpha[has], beta[has])
        pit[has] = lo + rng.random(int(has.sum())) * (hi - lo)               # randomized PIT for a discrete outcome
        for name in ("all", "intl_entrant"):
            mk = has & (np.ones(len(k), bool) if name == "all" else masks[name])
            if not mk.any():
                continue
            w = a[mk]
            shooting[f"{make}/{attempt}:{name}"] = {
                "units_with_attempts": int(mk.sum()), "attempts": float(w.sum()),
                "observed_pct": float(k[mk].sum() / w.sum()), "predicted_pct_attempt_weighted": float((q[mk] * w).sum() / w.sum()),
                "mae_pct_attempt_weighted": float((np.abs(k[mk] / w - q[mk]) * w).sum() / w.sum()),
                "pit_mean": float(pit[mk].mean()), "pit_share_below_0.05": float((pit[mk] < 0.05).mean()),
                "pit_share_above_0.95": float((pit[mk] > 0.95).mean())}
    # Per-40-minute rates on units with enough exposure, and assists/turnovers individually and as a ratio.
    minutes = units["minutes"].values.astype(float)
    exposure = minutes / 40.0                    # recorded minutes: the plug-in exposure (approximate)
    exact_exposure = latent / 40.0               # E[M* | G, J, M, x] / 40: the model's exact conditional exposure
    enough = minutes >= min_minutes
    rate_index = {n: i for i, n in enumerate(RATE_NAMES)}
    rates = {}
    for fam, names in RATE_FAMILIES.items():
        obs = sum(counts[:, idx[n]] for n in names)
        pred = sum(params_all["rates"][:, rate_index[n]] for n in names)
        # Reference law: rate × E[M*]/40 exactly as before (identical arithmetic); minute-dependent laws: the integrated mean.
        pred_count = sum(expected[:, rate_index[n]] for n in names) if minute_dependent else pred * exact_exposure
        for name in ("all", "intl_entrant"):
            mk = enough & (np.ones(len(obs), bool) if name == "all" else masks[name])
            if not mk.any():
                continue
            entry = {"n": int(mk.sum()), "denominator": "per 40 recorded minutes",
                     "observed_per40_mean": float((obs[mk] / exposure[mk]).mean()),
                     "predicted_per40_mean": float(pred[mk].mean()),
                     "mae_per40": float(np.abs(obs[mk] / exposure[mk] - pred[mk]).mean()),
                     "conditional_count_mae_exact": float(np.abs(obs[mk] - pred_count[mk]).mean()),
                     "conditional_count_mae_plugin_recorded_minutes": float(np.abs(obs[mk] - pred[mk] * exposure[mk]).mean())}
            if minute_dependent:
                entry["rate_definition"] = ("per-40 rate at the law's reference minutes; the exact count mean integrates the "
                                            "minute-dependent rate times exposure over the latent minutes")
            if fam in TRUNCATED_FAMILIES:
                # D-095: fouls are upper-truncated at foul_limit_per_game × games, so rate × exposure is not their mean and
                # the "exact" label does not hold. The truncated mean at the expected exposure is reported instead, as a
                # plug-in (the exact value would integrate the truncated mean over latent minutes and overtime).
                (rate_name,) = names
                cap = TRUNCATED_FAMILIES[fam] * units["games_played"].values.astype(float)
                disp = params_all["dispersions"][:, rate_index[rate_name]]
                trunc = truncated_nb_mean(pred_count, disp, cap)
                entry["conditional_count_mae_exact"] = None
                entry["conditional_count_mae_truncated_plugin"] = float(np.abs(obs[mk] - trunc[mk]).mean())
                entry["truncation_cap_per_game"] = TRUNCATED_FAMILIES[fam]
            rates[f"{fam}:{name}"] = entry
    ast, tov = counts[:, idx["AST"]], counts[:, idx["TOV"]]
    if minute_dependent:
        p_ast, p_tov = expected[:, rate_index["AST"]], expected[:, rate_index["TOV"]]
    else:
        p_ast, p_tov = params_all["rates"][:, rate_index["AST"]] * exact_exposure, params_all["rates"][:, rate_index["TOV"]] * exact_exposure
    ratio = {}
    for name in ("all", "intl_entrant"):
        mk = enough & (np.ones(len(ast), bool) if name == "all" else masks[name])
        if not mk.any():
            continue
        zero_to = mk & (tov == 0)
        pos = mk & (tov > 0)
        ratio[name] = {"n": int(mk.sum()), "zero_turnover_units": int(zero_to.sum()),
                       "observed_ast_to_ratio_mean_tov_gt0": float((ast[pos] / tov[pos]).mean()) if pos.any() else None,
                       "predicted_ast_to_ratio_mean_tov_gt0": float((p_ast[pos] / p_tov[pos]).mean()) if pos.any() else None,
                       "ratio_definition": "AST/TOV on units with TOV > 0; predicted ratio from expected counts at observed exposure"}
    return {"by_cohort": by_cohort, "shooting": shooting, "rates_per40": rates, "assists_turnovers": ratio,
            "per_unit": {"total": total, "opportunity": opp, "production_given_opportunity": production_given},
            "notes": ["opportunity = participation + games|participation + starts + recorded minutes|games,overtime with production integrated out",
                      "production|opportunity = total − opportunity (exact; respects the recording cell)",
                      "makes|attempts terms are minute-independent and exact; the remainder is attempts and other counts given opportunity",
                      "conditional_count_mae_exact uses E[M*|G,J,M,x] (latent minutes integrated over the recording cell and overtime, production excluded from the weights); the plug-in version with recorded minutes is approximate; per-40 observed rates use recorded minutes",
                      "both terms of the opportunity/production identity use the once-rounded kernel and marginalized overtime"],
            "expected_latent_minutes_mean": float(latent[np.isfinite(latent)].mean())}


NORMALIZER_FIX_TIME = "2026-09-30T21:28:00"     # D-072: strict-control normalization statistics exclude the excluded rows from here on


def normalizer_exclusion(run_payload: dict, run_dir=None) -> bool:
    """Which normalization convention a run was trained under (D-078). Manifests written after the fix record it as
    ``config["normalizer_exclusion"]``; for earlier manifests the run's completion time (``status.json``) decides,
    which is exact because no strict control was training across the fix. Only strict controls are affected; for the
    other arms the flag changes nothing."""
    cfg = run_payload.get("config", {})
    if "normalizer_exclusion" in cfg:
        return bool(cfg["normalizer_exclusion"])
    if run_dir is not None:
        status = Path(run_dir) / "status.json"
        if status.exists():
            import json as _json
            updated = _json.loads(status.read_text()).get("updated_at", "")
            return str(updated) >= NORMALIZER_FIX_TIME
    return False


def row_guard(run_payload: dict) -> bool:
    """Which row policy a run was trained under (D-095). Manifests written after the fix record ``config["row_guard"]``;
    earlier runs were trained with unresolved competition periods still in forward histories, normalization and the
    pool, so they are rebuilt that way."""
    return bool(run_payload.get("config", {}).get("row_guard", False))


REBUILD_LOG_TOLERANCE = 1e-4     # D-095: rebuilt vs run scores, nats per unit (largest gap seen across saved reports: 5.2e-6)


def check_tables(run_payload: dict, tab: dict, *, allow_mismatch: bool = False) -> dict:
    """The tables a run is rebuilt on must be the tables it was trained on (D-095): their manifest payload digest must
    equal the one the run recorded. Older manifests without a recorded digest are reported as unverified."""
    recorded = (run_payload.get("config", {}).get("tables_manifest") or {}).get("payload_sha256")
    supplied = tab["manifest"].get("payload_sha256")
    status = {"run_tables_sha256": recorded, "supplied_tables_sha256": supplied,
              "match": None if recorded is None else recorded == supplied, "mismatch_allowed": bool(allow_mismatch)}
    if status["match"] is False and not allow_mismatch:
        raise ValueError(f"Tables digest {str(supplied)[:12]}… differs from the run's training tables {str(recorded)[:12]}…; "
                         "rebuilding would refit vocabularies and normalization on different data (pass allow_table_mismatch to override)")
    return status


def fitted_model(run_payload: dict, run_dir):
    """The run's fitted-model artifact (D-095), validated against the digest its manifest recorded; None for runs
    trained before artifacts existed."""
    info = run_payload.get("artifact")
    if not info or run_dir is None:
        return None
    from ..model.artifact import load_fitted_model
    return load_fitted_model(Path(run_dir) / info["path"], expected_sha256=info["sha256"])


def rebuild_rules(run_payload: dict, *, foreign: bool = False) -> dict:
    """Keyword arguments for ``FoldDataset.build`` that reproduce a run's fitted preprocessing (review 2026-11-27): the
    rules the run recorded (absent = the legacy rules of every earlier run) and, when stopping outcomes are excluded, the
    stopping players from the same rule the trainer applied. On foreign tables the store already carries the artifact's
    vocabulary, which is kept. Scripts that rebuild a run from tables pass ``**rebuild_rules(payload)`` and read the
    vocabulary from the returned dataset's ``ds.store`` (under ``vocabulary="fitting_rows"`` it is the fold's own)."""
    cfg = run_payload["config"]
    prep = cfg.get("preprocessing")
    stop_rule = None
    if prep is not None:
        if prep.get("stopping_outcomes") == "excluded":
            cs = cfg.get("cross_stop") or {}
            stop_rule = stop_player_rule(int(run_payload["fold"]), cs.get("stopping_half"), int(cs.get("folds", 2)))
        if foreign:
            prep = {**prep, "vocabulary": "all_rows"}
    return {"preprocessing": prep, "stop_players": stop_rule}


def check_rebuild(run_payload: dict, run_dir, ds) -> bool:
    """For a run with a fitted-model artifact, require a dataset rebuilt from its training tables to carry exactly the
    artifact's vocabulary, static vocabulary and normalizers (raises otherwise). A rebuild under the wrong preprocessing
    rules can reproduce saved scores to ~1e-4, inside the export scripts' numerical tolerance, so the scores alone do not
    catch it (2026-11-27). Returns False when the run has no artifact (nothing to compare)."""
    fitted = fitted_model(run_payload, run_dir)
    if fitted is None:
        return False
    fitted.check_preprocessing(vocab=ds.store.vocab, static_vocab=ds.static_vocab, normalizer=ds.normalizer,
                               summary_normalizer=ds.summary_normalizer)
    return True


def rebuild_key(run_payload: dict) -> tuple:
    """Hashable identity of ``rebuild_rules`` for scripts that share one rebuilt dataset among runs (part of their key)."""
    cfg = run_payload["config"]
    prep = cfg.get("preprocessing")
    if prep is None:
        return (None,)
    cs = cfg.get("cross_stop") or {}
    return (tuple(sorted(prep.items())), int(run_payload["fold"]), cs.get("stopping_half"), int(cs.get("folds", 2)))


def _rebuild(run_payload: dict, tables_dir: Path, run_dir=None, *, allow_table_mismatch: bool = True):
    """Rebuild a run's evaluation data and network. Runs with a fitted-model artifact (D-095) restore their vocabulary,
    normalizer and weights from it: on the training tables the rebuilt preprocessing must equal the artifact's (else
    the call fails); on other tables (only with ``allow_table_mismatch``) the artifact's preprocessing is used as is.
    Older runs are rebuilt from the tables and their weights loaded by the caller."""
    from .train import protocol_test_season
    tab = read_tables(tables_dir)
    tab["tables_check"] = check_tables(run_payload, tab, allow_mismatch=allow_table_mismatch)
    fitted = fitted_model(run_payload, run_dir)
    units = tab["units"]
    cfg = run_payload["config"]
    # D-095: the registered test season (as the run recorded it), not the supplied tables' last season.
    protocol_test = int(cfg.get("protocol_test_season", protocol_test_season()))
    test_players = (frozenset() if cfg.get("deploy") else
                    frozenset(units.loc[(units["season"] == protocol_test) & units["intl_entrant"], "player_id"]))
    dobs = F.player_dobs(tab)
    fs = F.schema_from_config(cfg, units)                        # the run's feature schema (D-065)
    foreign = fitted is not None and tab["tables_check"]["match"] is not True
    store = (fitted.store(tab["games"], dobs=dobs) if foreign else
             F.GameStore.from_frame(tab["games"], dobs=dobs, schema=fs, row_guard=row_guard(run_payload)))
    fold_season = int(run_payload["fold"])
    fold = Fold(fold_season, "deployment" if cfg.get("deploy") else "development" if fold_season <= 2023 else "selection")
    rw = cfg.get("reconstruction_windows") or {}
    # Review 2026-11-27: runs record their fitted-preprocessing rules (absent = the legacy rules of every earlier run) and
    # are rebuilt with them; the stopping players come from the same rule the trainer applied. On foreign tables the store
    # already carries the artifact's vocabulary, which is kept.
    ds = FoldDataset.build(tab, fold, store, test_cohort_players=test_players, index=player_index(tab["games"]),
                           seed=int(run_payload["seed"]), exclude_assumed_zeros=bool(cfg.get("exclude_assumed_zeros", False)),
                           k_values=tuple(rw.get("k_values", (1, 2, 3))), max_years=rw.get("max_years", 4),
                           exclude_post_first_season=str(cfg.get("post_first_season_logs", "included")).startswith("excluded"),
                           label_scope=cfg.get("label_scope", "all"),
                           weighting=cfg.get("weighting", "player_balanced"), first_year_share=cfg.get("first_year_share"),
                           normalizer_exclusion=normalizer_exclusion(run_payload, run_dir),
                           backward_reader=rw.get("reader", "latest"),      # D-109: runs record their reconstruction reader
                           **rebuild_rules(run_payload, foreign=foreign))
    store = ds.store
    if fitted is not None:
        return tab, restore_preprocessing(ds, fitted, foreign=foreign), fitted.build_model()
    vocab_sizes = [len(store.vocab[c]) for c in F.CATEGORICAL]
    static_sizes = [len(v) for v in ds.static_vocab.values()]
    kind = run_payload.get("model", "tower")
    pretrained = run_payload.get("config", {}).get("pretraining") is not None
    from ..model.pool import CONTEXT_FIELDS
    widths = {"n_fields": len(fs.field_names), "n_static": len(fs.static_continuous)}
    from ..model.tower import ARCHITECTURE_KEYS
    arch = {k: v for k, v in cfg.get("architecture", {}).items() if k in ARCHITECTURE_KEYS}   # D-070, D-074
    model = (ReferenceTower(vocab_sizes, static_sizes, SeasonParameters(), n_context=len(CONTEXT_FIELDS) if pretrained else 0, **widths, **arch)
             if kind == "tower" else AggregateBaseline(vocab_sizes, static_sizes, SeasonParameters(), **widths))
    return tab, ds, model


def restore_preprocessing(ds: FoldDataset, fitted, *, foreign: bool) -> FoldDataset:
    """The dataset with the fitted model's preprocessing. On other tables (``foreign``) the artifact's normalizer, static
    vocabulary and — when it carries them (artifacts from 2026-11-27) — summary statistics replace the rebuilt ones, so
    adding an unrelated player to the tables cannot move a player's standardized inputs. On the training tables the
    rebuilt preprocessing must equal the artifact's, else the call fails."""
    import dataclasses
    if foreign:
        extra = {"summary_normalizer": fitted.summary_normalizer} if fitted.summary_normalizer is not None else {}
        return dataclasses.replace(ds, normalizer=fitted.normalizer, static_vocab=fitted.static_vocab, **extra)
    fitted.check_preprocessing(vocab=ds.store.vocab, static_vocab=ds.static_vocab, normalizer=ds.normalizer,
                               summary_normalizer=ds.summary_normalizer)
    return ds


def _publish_report(run: Path, table: pd.DataFrame, report: dict) -> None:
    """Write per_player_predictions.csv and report.json together (review 2026-11-27, finding 9): both are staged in a
    private directory and then linked into the run directory without overwriting; if the second link fails the first is
    removed, so a failed or repeated report leaves an earlier pair byte-for-byte intact and never a mixed pair."""
    import os
    import shutil
    import tempfile
    from ..serialization import encode_nonfinite
    csv_path, json_path = run / "per_player_predictions.csv", run / "report.json"
    existing = [p.name for p in (csv_path, json_path) if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite the report outputs {existing} in {run}")
    staging = Path(tempfile.mkdtemp(prefix=".report_staging_", dir=run))
    try:
        table.to_csv(staging / csv_path.name, index=False)
        write_manifest(staging / json_path.name, encode_nonfinite(report))
        os.link(staging / csv_path.name, csv_path)                 # fails, changing nothing, if the file appeared meanwhile
        try:
            os.link(staging / json_path.name, json_path)
        except BaseException:
            csv_path.unlink(missing_ok=True)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def report_run(*, run: Path, tables: Path, compare: Path | None = None, draws: int = 100, n_rescore: int = 25,
               batch_size: int = 256, seed: int = 20260901, allow_table_mismatch: bool = False) -> dict:
    run = Path(run)
    for name in ("per_player_predictions.csv", "report.json"):     # fail before any work, and before writing anything (finding 9)
        if (run / name).exists():
            raise FileExistsError(f"Refusing to overwrite {run / name}: a report of this run exists")
    payload = load_manifest(run / "run.json")
    per_unit = pd.read_csv(run / "per_unit.csv")
    tab, ds, model = _rebuild(payload, tables, run, allow_table_mismatch=allow_table_mismatch)
    state = torch.load(run / "tower_state.pt", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    examples = ds.evaluation_examples()
    units = ds.eval_units.reset_index(drop=True)
    assert list(units["unit_id"]) == list(per_unit["unit_id"]), "run per_unit.csv does not match the rebuilt evaluation set"
    masks = cohort_masks(units)
    lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=int(payload["numerical"]["eval_quadrature"]["nodes"])
                                         if "numerical" in payload else 32)
    # Per-row parameters and likelihood components (each model's own law: D-130, D-147, D-147 amendment).
    PARAM_KEYS = parameter_keys(model)
    COMP_KEYS = ("total", "participation", "games_given_participation", "starts", "rest")
    params_all = {k: [] for k in PARAM_KEYS}
    comps = {k: [] for k in COMP_KEYS}
    from .train import marginal_batch
    conditioned_total = []
    with torch.no_grad():
        for group in _batches(examples, batch_size, None):
            batch = F.collate(group)
            p = model(batch)
            for k in params_all:
                params_all[k].append(p[k].detach())
            sb = season_batch(batch)
            # Every block of the report uses the reported convention: overtime marginalized (D-029, D-034).
            c = lik.log_prob_components(marginal_batch(sb), params=p)
            for k in comps:
                comps[k].append(c[k])
            conditioned_total.append(lik.log_prob(sb, params=p)[0])
    params_all = {k: torch.cat(v).numpy() for k, v in params_all.items()}
    comps = {k: torch.cat(v).numpy() for k, v in comps.items()}
    nll = -comps["total"]                                   # marginal, identical to _score(..., marginal=True)
    nll_conditioned = -torch.cat(conditioned_total).numpy()   # training convention, reported only for reference
    finite = np.isfinite(nll)
    base_params = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in payload["baseline"]["parameters"].items()}
    nll_baseline = _score(lik, examples, batch_size=batch_size, params=base_params, marginal=True)
    # The run scored these units with the same checkpoint; the rebuilt scores must reproduce them. Runs that
    # predate the marginal score definition stored the conditioned score, so the check is against that.
    run_nll = per_unit["nll_tower"].values
    run_was_conditioned = "nll_tower_conditioned_overtime" not in per_unit
    rebuilt = nll_conditioned if run_was_conditioned else nll
    # D-095: every unit is checked; a unit finite on one side only is an unbounded gap, and a gap beyond the
    # registered tolerance stops the report (the rebuild is not the model that was scored).
    same_finiteness = np.isfinite(rebuilt) == np.isfinite(run_nll)
    both = np.isfinite(rebuilt) & np.isfinite(run_nll)
    rebuild_gap = (math.inf if not same_finiteness.all() else
                   float(np.abs(rebuilt[both] - run_nll[both]).max()) if both.any() else 0.0)
    if rebuild_gap > REBUILD_LOG_TOLERANCE and not allow_table_mismatch:
        raise RuntimeError(f"Rebuilt scores differ from the run's by {rebuild_gap:.3g} nats (tolerance {REBUILD_LOG_TOLERANCE:g}); "
                           f"tables check: {tab['tables_check']}")
    parts_sum = comps["participation"] + comps["games_given_participation"] + comps["starts"] + comps["rest"]
    sum_check = float(np.abs(parts_sum[finite] - comps["total"][finite]).max())
    assumed = (units["evidence"].astype("string") == ASSUMED_ZERO).to_numpy(dtype=bool, na_value=False)
    decomposition = {"convention": "overtime marginalized (same as every other block)", "sum_check_max_abs": sum_check,
                     "rebuild_vs_run_max_abs": rebuild_gap}
    for label, m in (("all", finite), ("without_assumed_zeros", finite & ~assumed), ("assumed_zeros_only", finite & assumed),
                     ("intl_entrant", finite & masks["intl_entrant"])):
        decomposition[label] = {"n": int(m.sum()), **{k: float((-comps[k][m]).mean()) if m.any() else None for k in COMP_KEYS}}
    # Component diagnostics (D-032), declared before any B/C result: exact decomposition of the marginal score
    # into opportunity (participation, games given participation, starts, recorded minutes given games and
    # overtime with production integrated out) and the counts given the observed opportunity; the
    # makes-given-attempts terms separately (they do not depend on minutes); per-40-minute rate and shooting
    # summaries; and the conditional expectation of counts at the observed exposure.
    compare_components = None
    other_params = None
    components = component_diagnostics(lik, examples, model, params_all, units, masks, batch_size=batch_size)
    per_unit_components = components.pop("per_unit")
    # Paired comparison against a second run on the same fold: its checkpoint is rescored on the same
    # examples with the same (marginal) definition, so both sides are like for like.
    paired = None
    delta_disagreement = None
    nll_compare = None
    if compare is not None:
        compare = Path(compare)
        other_payload = load_manifest(compare / "run.json")
        if int(other_payload["fold"]) != int(payload["fold"]) or int(other_payload["seed"]) != int(payload["seed"]):
            raise ValueError("The comparison run must share the fold and seed (same evaluation examples and normalizer)")
        _, ds_other, other_model = _rebuild(other_payload, tables, compare, allow_table_mismatch=allow_table_mismatch)
        # The comparison checkpoint is scored on inputs built with ITS OWN normalizer and vocabularies
        # (preprocessing is part of the model), on the same units, aligned by unit id (D-034 addendum).
        other_examples = ds_other.evaluation_examples()
        if list(ds_other.eval_units["unit_id"]) != list(units["unit_id"]):
            raise ValueError("The comparison run's evaluation units differ from this run's")
        other_model.load_state_dict(torch.load(compare / "tower_state.pt", weights_only=True))
        other_model.eval()
        nll_compare = _score(lik, other_examples, batch_size=batch_size, tower=other_model, marginal=True)
        delta = nll_compare - nll
        paired = {"compare_run": str(compare), "compare_model": other_payload.get("model", "tower"), "compare_arm": other_payload.get("arm"),
                  "definition": "marginal nll(compare) - marginal nll(this run) per player-season; positive favours this run",
                  **_paired(delta, masks, nll, nll_compare)}
        delta_disagreement = np.abs(delta)
        compare_components = component_diagnostics(lik, other_examples, other_model, None, units, masks, batch_size=batch_size, cohorts_only=True)
        # The comparison model's parameters by ITS OWN law (review 2026-11-27): a volume-aware, linked or conditional law of
        # the comparison checkpoint alone is kept in its predictive simulation, as its log score already used it.
        other_params = model_parameters(other_model, other_examples, batch_size)
    with np.errstate(invalid="ignore"):
        baseline_paired = _paired(nll_baseline - nll, masks, nll, nll_baseline)
    # Paired component differences against the comparison model (compare − this run), per cohort.
    component_paired = None
    if compare_components is not None:
        other = compare_components.pop("per_unit")
        component_paired = {}
        for key in ("total", "opportunity", "production_given_opportunity"):
            d = other[key] - per_unit_components[key]          # log-probability difference; positive = this run better
            component_paired[key] = _paired(-d, masks)          # in NLL terms: nll(compare) − nll(this)
        components["compare_by_cohort"] = compare_components["by_cohort"]
        components["paired_compare_minus_this"] = component_paired
    # Reconciliation (D-034): on the rows where both scores are finite, the paired mean equals the
    # difference of the two displayed means, and each model's opportunity + production sums to its total.
    reconciliation = {}
    for name in ["all"] + STRATA:
        m = finite & (np.ones(len(nll), bool) if name == "all" else masks[name])
        if nll_compare is not None:
            m = m & np.isfinite(nll_compare)
        entry = {"n": int(m.sum()), "mean_this_run": float(nll[m].mean()) if m.any() else None}
        if nll_compare is not None and m.any():
            entry.update({"mean_compare": float(nll_compare[m].mean()), "paired_mean_compare_minus_this": float((nll_compare - nll)[m].mean()),
                          "difference_of_means": float(nll_compare[m].mean() - nll[m].mean())})
            entry["reconciles"] = abs(entry["paired_mean_compare_minus_this"] - entry["difference_of_means"]) < 1e-9
        reconciliation[name] = entry
    # Participation calibration and predictive summaries from the fitted season distribution.
    rng = np.random.default_rng(seed)
    observed_zero = (units["games_played"].values == 0).astype(float)
    p_zero = 1.0 - params_all["pi_g"]
    calibration = reliability(p_zero, observed_zero)
    schedules = units["scheduled_games"].values.astype(int)

    def predictive(params, seed_offset):
        # Shot volume and makes for twos and threes are forecast outputs in their own right (user, 2026-11-16): the same
        # simulated seasons, so the existing columns are unchanged.
        return simulate_predictive(params, schedules, draws, seed + seed_offset)

    pred, lo, hi = predictive(params_all, 0)
    observed = {"games": units["games_played"].values.astype(float), "minutes": units["minutes"].values.astype(float),
                "points": units["points"].values.astype(float)}
    # Held-out player predictions side by side (D-035): observed outcome, this model, and the comparison model.
    table = pd.DataFrame({"unit_id": units["unit_id"].values, "player_id": units["player_id"].values,
                          **{k: v for k, v in masks.items()},
                          "obs_games": observed["games"], "obs_minutes": observed["minutes"], "obs_points": observed["points"],
                          "nll_this": nll})
    counts_obs = units[F.TARGET_COUNTS].values.astype(float)
    ci = {n: i for i, n in enumerate(COUNT_NAMES)}
    for key, name in (("fg2a", "A2"), ("fg2m", "K2"), ("fg3a", "A3"), ("fg3m", "K3")):
        observed[key] = counts_obs[:, ci[name]]
        table[f"obs_{key}"] = observed[key]
    with np.errstate(divide="ignore", invalid="ignore"):
        table["obs_2p_pct"] = counts_obs[:, ci["K2"]] / counts_obs[:, ci["A2"]]
        table["obs_3p_pct"] = counts_obs[:, ci["K3"]] / counts_obs[:, ci["A3"]]
        table["obs_ast_per40"] = counts_obs[:, ci["AST"]] / (observed["minutes"] / 40.0)
        table["obs_tov_per40"] = counts_obs[:, ci["TOV"]] / (observed["minutes"] / 40.0)
    ri = {n: i for i, n in enumerate(RATE_NAMES)}

    def attach(tag, params, p_, l_, h_):
        for k in p_:
            table[f"{tag}_{k}_mean"] = p_[k]
            table[f"{tag}_{k}_lo90"] = l_[k]
            table[f"{tag}_{k}_hi90"] = h_[k]
        table[f"{tag}_2p_pct"] = params["makes_alpha"][:, 0] / (params["makes_alpha"][:, 0] + params["makes_beta"][:, 0])
        table[f"{tag}_3p_pct"] = params["makes_alpha"][:, 1] / (params["makes_alpha"][:, 1] + params["makes_beta"][:, 1])
        table[f"{tag}_ast_per40"] = params["rates"][:, ri["AST"]]
        table[f"{tag}_tov_per40"] = params["rates"][:, ri["TOV"]]
        table[f"{tag}_p_zero_games"] = 1.0 - params["pi_g"]

    attach("this", params_all, pred, lo, hi)
    if other_params is not None:
        pred_c, lo_c, hi_c = predictive(other_params, 1)
        attach("compare", other_params, pred_c, lo_c, hi_c)
        table["nll_compare"] = nll_compare
    supporting = {}
    for k in pred:
        p_, l_, h_ = map(np.asarray, (pred[k], lo[k], hi[k]))
        supporting[k] = {"mae": float(np.abs(p_ - observed[k]).mean()),
                         "mae_intl_entrant": float(np.abs(p_ - observed[k])[masks["intl_entrant"]].mean()) if masks["intl_entrant"].any() else None,
                         "coverage_90": interval_coverage(l_, h_, observed[k]),
                         "coverage_90_intl_entrant": interval_coverage(l_[masks["intl_entrant"]], h_[masks["intl_entrant"]], observed[k][masks["intl_entrant"]]) if masks["intl_entrant"].any() else None}
    # Reference rescoring: random units and the largest disagreements. The SciPy reference marginalizes
    # overtime, so both sides are compared in marginalized mode at identical per-row parameters, kernel,
    # and realized schedule; the run's conditioned score (observed overtime) is reported alongside.
    order = np.argsort(-(delta_disagreement if delta_disagreement is not None else np.abs(nll_baseline - nll)))
    chosen = sorted(set(rng.choice(np.flatnonzero(finite), min(n_rescore, int(finite.sum())), replace=False).tolist()) | set(order[:n_rescore].tolist()))
    sub_examples = [examples[i] for i in chosen]
    sub_batch = F.collate(sub_examples)
    sb = season_batch(sub_batch)
    sb_marginal = sb.__class__(sb.games, sb.starts, sb.recorded_minutes, sb.counts, sb.schedule, None, None)
    sub_params = {k: torch.as_tensor(params_all[k][chosen], dtype=torch.float64) for k in PARAM_KEYS}
    with torch.no_grad():
        torch_marginal, _ = lik.log_prob(sb_marginal, params=sub_params)
    rescored = []
    for j, i in enumerate(chosen):
        u = units.iloc[i]
        outcome = SeasonOutcome(int(u["games_played"]), int(u["starts"]), float(round(u["minutes"])),
                                {n: int(u[c]) for n, c in zip(COUNT_NAMES, F.TARGET_COUNTS)})
        ref = SeasonModel(row_parameters(params_all, i), lik.kernel, lik.accuracy).log_prob(outcome, int(schedules[i]))
        tm = float(torch_marginal[j])
        rescored.append({"unit_id": u["unit_id"], "torch_marginalized": tm, "reference_marginalized": float(ref),
                         # review 2026-11-27: the conditioned score of this function, not the marginal a second time
                         "torch_conditioned_on_observed_overtime": float(-nll_conditioned[i]), "reported_marginal_nll": float(nll[i]),
                         "overtime_known": bool(units.iloc[i]["overtime_known"]),
                         "abs_diff": float(abs(ref - tm)) if np.isfinite(ref) and np.isfinite(tm) else None})
    diffs = [r["abs_diff"] for r in rescored if r["abs_diff"] is not None]
    numerical = {"reference_rescoring": {"n": len(rescored), "comparison": "torch vs SciPy, both marginalizing overtime, same per-row parameters, once-rounded kernel, realized S",
                                         "max_abs_diff_nats": max(diffs) if diffs else None,
                                         "mean_abs_diff_nats": float(np.mean(diffs)) if diffs else None, "rows": rescored},
                 "components_sum_check_max_abs": sum_check, "rebuild_vs_run_max_abs": rebuild_gap,
                 "from_run": payload.get("numerical")}
    counts = payload["counts"]
    population = {"training": {"forward_units": counts["train_forward"], "reconstruction_windows": counts["train_reconstruction"],
                               "stop_units": counts["stop_units"]},
                  "evaluation": {name: int(masks[name].sum()) for name in STRATA} | {"all": int(len(units))},
                  # review 2026-11-27: the strata's definition and how many units the model sees no game of
                  "cohort_definition": history_cohort_summary(units, ds.visible_history_counts())}
    games_cols = set(tab["games"].columns)
    reproducibility = {"tables": str(tables), "tables_manifest_sha256": tab["manifest"].get("payload_sha256"),
                       "tables_check": tab["tables_check"], "row_guard": row_guard(payload),
                       "rebuild_log_tolerance": REBUILD_LOG_TOLERANCE,
                       "table_digests": {k: v["sha256"] for k, v in tab["manifest"]["tables"].items()},
                       "checkpoint_sha256": file_sha256(run / "tower_state.pt"), "config": payload["config"],
                       "seed": payload["seed"], "arm": payload["arm"], "model": payload.get("model", "tower"),
                       "parameters": payload.get("parameters"),
                       "active_exclusions": {
                           "fold_cohort_and_test_cohort_players_held_out": True,
                           "exclude_assumed_zeros_in_training": bool(payload["config"].get("exclude_assumed_zeros", False)),
                           "unresolved_season_period_games_excluded": "season_guard" in games_cols,
                           "note": ("tables carry no season_guard column: the D-028 unresolved-period exclusion is inert for this run"
                                    if "season_guard" not in games_cols else "season_guard present: D-028 exclusion active")},
                       "code": {"source_digests_now": source_digests(),
                                "note": ("Run processes loaded the package at launch; changes made after launch (D-028: "
                                         "season_guard/season_verified columns, unresolved-period exclusion, exclude_assumed_zeros "
                                         "option, log_prob_components, tables_manifest config field) did not affect training or "
                                         "scoring. Decisions active at launch: D-024 to D-027.")}}
    summary = {"fold": payload["fold"], "arm": payload["arm"], "model": payload.get("model", "tower"),
               "forecast_definition": payload["config"].get("schedule", "realized_S_scenario"),
               "score_definition": "marginal NLL of (G, J, M, B), overtime summed out",
               # Review 2026-11-27: means over every evaluation unit (an infinite score makes them "+inf"); the zero-probability
               # units are counted, and the finite-row mean of this run is kept under its own name.
               "n_units": int(len(nll)), "zero_probability_units": int(np.isposinf(nll).sum()),
               "nll_mean": float(nll.mean()), "nll_mean_finite_rows": float(nll[finite].mean()) if finite.any() else None,
               "nll_baseline_mean": float(nll_baseline.mean()),
               "nll_conditioned_mean": float(nll_conditioned.mean()),
               "nll_compare_mean": float(nll_compare.mean()) if nll_compare is not None else None,
               "paired_vs_compare": {k: v for k, v in paired.items() if k in ("all", "intl_entrant", "first_year", "later_year_intl")} if paired else None,
               "paired_vs_baseline": {k: baseline_paired[k] for k in ("all", "intl_entrant", "first_year", "later_year_intl")},
               "participation_brier": calibration["brier"], "reference_max_abs_diff": numerical["reference_rescoring"]["max_abs_diff_nats"]}
    report = {"kind": "fold_report", "summary": summary, "population": population, "paired_comparison": paired,
              "paired_vs_baseline": baseline_paired, "components": components, "reconciliation": reconciliation,
              "conventions": {"all_blocks": "overtime marginalized; once-rounded kernel; realized schedule",
                              "nll_conditioned_mean": "training convention (observed overtime), reference only",
                              "preprocessing": "each checkpoint scored on inputs built with its own run's normalizer and vocabularies; units aligned by id"},
              "decomposition": decomposition, "assumed_zero_units_in_evaluation": int(assumed.sum()),
              "participation_calibration": calibration, "supporting_performance": supporting, "draws": draws,
              "numerical": numerical, "reproducibility": reproducibility, "evaluation_by_cohort": payload["evaluation"]}
    _publish_report(run, table, report)
    return report
