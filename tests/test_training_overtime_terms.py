"""The per-row overtime counts used in gradient steps (2026-11-16) against the adaptive sum."""
import numpy as np
import torch

from fpp.experiments.gradcheck import structural_cases
from fpp.model.distributions import SeasonParameters
from fpp.model.torch_likelihood import DTYPE, DifferentiableSeasonLikelihood, InterceptOnlySeasonModel, SeasonBatch, expand_parameters


def _setup():
    cases, draws = structural_cases(SeasonParameters(), np.random.default_rng(3), 32)
    batch = SeasonBatch.from_outcomes(list(cases.values()) + draws, 32)
    params = {k: v.detach().to(DTYPE) for k, v in expand_parameters(InterceptOnlySeasonModel(SeasonParameters()).constrained(), len(batch)).items()}
    return batch, params


def test_counts_cover_the_feasible_overtime_and_the_poisson_tail():
    batch, params = _setup(); lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=12)
    terms = lik.overtime_terms_for_tail(batch, params["nu"], 1e-10)
    needed = torch.ceil(((batch.recorded_minutes - batch.games.to(DTYPE) * 40.0) / 5.0).clamp(min=0)).long()
    assert bool((terms >= needed + 7).all()) and terms.dtype == torch.long
    mu = batch.games.to(DTYPE) * params["nu"]
    assert bool((torch.special.gammainc(terms.to(DTYPE), mu.clamp(min=1e-12)) <= 1e-10)[needed == 0].all())      # Pr(O >= terms) = Pr(O > terms - 1)


def test_fixed_counts_reproduce_the_adaptive_score():
    batch, params = _setup(); lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=12)
    with torch.no_grad():
        adaptive, diag = lik.log_prob(batch, params=params)
        fixed, _ = lik.log_prob(batch, params=params, overtime_terms=lik.overtime_terms_for_tail(batch, params["nu"], 1e-10))
    both = torch.isfinite(adaptive)
    assert bool((torch.isfinite(fixed) == both).all())
    assert float((fixed[both] - adaptive[both]).abs().max()) < 1e-7
    assert int(lik.overtime_terms_for_tail(batch, params["nu"], 1e-10).max()) <= int(diag.overtime_terms) + 8


def test_run_arm_and_the_command_line_take_the_option():
    import inspect
    from pathlib import Path

    import fpp.cli
    from fpp.experiments.train import run_arm
    assert inspect.signature(run_arm).parameters["train_overtime_tail"].default is None      # off unless asked for
    source = Path(fpp.cli.__file__).read_text()
    assert "--train-overtime-tail" in source and "train_overtime_tail=args.train_overtime_tail" in source
