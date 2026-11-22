"""The vectorized likelihood path (2026-11-16) against the original loop: same values and gradients to floating-point
reassociation, with and without observed overtime, with production, without it, and for the first-moment integrand."""
import unittest

import numpy as np
import torch

from fpp.experiments.gradcheck import structural_cases
from fpp.model.distributions import SeasonParameters
from fpp.model.torch_likelihood import (DTYPE, DifferentiableSeasonLikelihood, InterceptOnlySeasonModel, SeasonBatch,
                                        expand_parameters)

SCHEDULE = 32


def _batch(seed: int, observed_overtime: bool) -> SeasonBatch:
    params = SeasonParameters(); rng = np.random.default_rng(seed)
    cases, draws = structural_cases(params, rng, SCHEDULE)
    batch = SeasonBatch.from_outcomes(list(cases.values()) + draws, SCHEDULE)
    if not observed_overtime:
        return batch
    B = len(batch); o = torch.tensor(rng.integers(0, 4, B), dtype=torch.long)
    fits = batch.recorded_minutes <= batch.games.to(DTYPE) * 40.0 + 5.0 * o.to(DTYPE)
    known = fits & (batch.games > 0) & torch.tensor(rng.random(B) < 0.7)          # a mix of observed and unobserved overtime
    return SeasonBatch(batch.games, batch.starts, batch.recorded_minutes, batch.counts, batch.schedule, o, known)


def _row_parameters(B: int, seed: int) -> dict:
    """Per-row parameters around the defaults, as leaves that require gradients."""
    shared = expand_parameters(InterceptOnlySeasonModel(SeasonParameters()).constrained(), B)
    g = torch.Generator().manual_seed(seed); out = {}
    for k, v in shared.items():
        v = v.detach().to(DTYPE)
        if k in ("pi_g", "pi_m"):
            x = torch.sigmoid(torch.logit(v.clamp(1e-3, 1 - 1e-3)) + 0.3 * torch.randn(v.shape, generator=g, dtype=DTYPE))
        else:
            x = v * torch.exp(0.2 * torch.randn(v.shape, generator=g, dtype=DTYPE))
        out[k] = x.clone().requires_grad_(True)
    return out


class VectorizedLikelihoodTests(unittest.TestCase):
    def _compare(self, observed_overtime: bool, production: bool, moment: bool, nodes: int = 16):
        batch = _batch(20260901 + int(observed_overtime), observed_overtime); values, grads = [], []
        for vectorized in (True, False):
            params = _row_parameters(len(batch), 7)
            lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=nodes, vectorized=vectorized)
            lp, diag = lik.log_prob(batch, params=params, production=production, moment=moment)
            finite = torch.isfinite(lp); self.assertTrue(bool(finite.any()))
            lp[finite].sum().backward()
            values.append((lp.detach(), diag.overtime_terms_per_row)); grads.append({k: v.grad.clone() for k, v in params.items() if v.grad is not None})
        (fast, terms_fast), (ref, terms_ref) = values
        self.assertTrue(bool((torch.isfinite(fast) == torch.isfinite(ref)).all()))
        both = torch.isfinite(ref)
        self.assertLess(float((fast[both] - ref[both]).abs().max()), 1e-9)
        self.assertTrue(bool((terms_fast == terms_ref).all()))
        self.assertEqual(set(grads[0]), set(grads[1]))
        for k in grads[0]:
            scale = float(grads[1][k].abs().max()) + 1.0
            self.assertLess(float((grads[0][k] - grads[1][k]).abs().max()) / scale, 1e-8, k)

    def test_joint_score_with_unobserved_overtime(self):
        self._compare(False, True, False)

    def test_joint_score_with_observed_overtime(self):
        self._compare(True, True, False)

    def test_opportunity_score_without_production(self):
        self._compare(True, False, False)

    def test_first_moment_integrand(self):
        self._compare(True, False, True)

    def test_vectorized_production_matches_the_loop_elementwise(self):
        batch = _batch(5, False); B = len(batch); params = {k: v.detach() for k, v in _row_parameters(B, 3).items()}
        m = torch.rand(B, 9, dtype=DTYPE) * (batch.games.to(DTYPE)[:, None] * 40.0 + 1.0) + 1e-3
        fast = DifferentiableSeasonLikelihood(None, quadrature_nodes=8)._production_logpmf(batch.counts, m, batch.games, params)
        ref = DifferentiableSeasonLikelihood(None, quadrature_nodes=8, vectorized=False)._production_logpmf(batch.counts, m, batch.games, params)
        same = torch.isfinite(ref)
        self.assertTrue(bool((torch.isfinite(fast) == same).all()))
        self.assertLess(float((fast[same] - ref[same]).abs().max()), 1e-9)


if __name__ == "__main__":
    unittest.main()
