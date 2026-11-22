"""D-130: the volume-aware makes law. Off (gamma absent or zero) it is the law of every earlier run, exactly; on, the
differentiable likelihood, the reference log-probability and the sampler agree, and the heads carry three learned scalars."""
import math

import numpy as np
import torch

from fpp.model import production
from fpp.model.production import MAKE_ATTEMPTS, VOLUME_CENTER, ProductionParameters, volume_shapes
from fpp.model.torch_likelihood import beta_binomial_logpmf, expand_parameters, volume_makes
from fpp.model.tower import ARCHITECTURE_DEFAULTS, OutcomeHeads


def test_zero_gamma_is_the_earlier_law_exactly():
    assert volume_shapes(7.0, 13.0, 55, 0.0, VOLUME_CENTER["K3"]) == (7.0, 13.0)
    base = ProductionParameters()
    counts = {"A2": 80, "K2": 41, "A3": 60, "K3": 22, "Af": 30, "Kf": 21, "ORB": 20, "DRB": 60, "AST": 30, "STL": 10, "BLK": 5, "TOV": 25, "PF": 30}
    explicit = ProductionParameters(makes_gamma=dict.fromkeys(MAKE_ATTEMPTS, 0.0))
    assert production.log_prob(counts, 600.0, 30, base) == production.log_prob(counts, 600.0, 30, explicit)
    assert ARCHITECTURE_DEFAULTS["volume_law"] is False


def test_concentration_is_kept_and_mean_moves_with_attempts():
    a, b = volume_shapes(7.0, 13.0, 120, 0.2, VOLUME_CENTER["K3"])
    assert math.isclose(a + b, 20.0, rel_tol=1e-12)
    lo = volume_shapes(7.0, 13.0, 5, 0.2, VOLUME_CENTER["K3"]); hi = volume_shapes(7.0, 13.0, 200, 0.2, VOLUME_CENTER["K3"])
    assert lo[0] / 20.0 < 7.0 / 20.0 < hi[0] / 20.0
    at_centre = volume_shapes(7.0, 13.0, 30, 0.2, VOLUME_CENTER["K3"])
    assert math.isclose(at_centre[0], 7.0, rel_tol=1e-12) and math.isclose(at_centre[1], 13.0, rel_tol=1e-12)


def test_tensor_and_reference_forms_agree():
    rng = np.random.default_rng(0)
    al, be = rng.uniform(0.5, 30, 50), rng.uniform(0.5, 30, 50); att = rng.integers(0, 250, 50).astype(float); g = rng.uniform(-0.4, 0.4, 50)
    ta, tb = volume_makes(*(torch.tensor(v, dtype=torch.float64) for v in (al, be, att, g)), torch.tensor(VOLUME_CENTER["K3"], dtype=torch.float64))
    ref = np.array([volume_shapes(a_, b_, n_, g_, VOLUME_CENTER["K3"]) for a_, b_, n_, g_ in zip(al, be, att, g)])
    assert np.allclose(ta.numpy(), ref[:, 0], rtol=1e-10) and np.allclose(tb.numpy(), ref[:, 1], rtol=1e-10)


def test_reference_log_prob_uses_the_law():
    counts = {"A2": 80, "K2": 41, "A3": 140, "K3": 55, "Af": 30, "Kf": 21, "ORB": 20, "DRB": 60, "AST": 30, "STL": 10, "BLK": 5, "TOV": 25, "PF": 30}
    off = ProductionParameters(); on = ProductionParameters(makes_gamma={"K2": 0.0, "K3": 0.25, "Kf": 0.0})
    d = production.log_prob(counts, 900.0, 30, on) - production.log_prob(counts, 900.0, 30, off)
    k, a = torch.tensor(55.0, dtype=torch.float64), torch.tensor(140.0, dtype=torch.float64)
    al, be = torch.tensor(7.0, dtype=torch.float64), torch.tensor(13.0, dtype=torch.float64)
    a2, b2 = volume_makes(al, be, a, torch.tensor(0.25, dtype=torch.float64), torch.tensor(VOLUME_CENTER["K3"], dtype=torch.float64))
    expect = float(beta_binomial_logpmf(k, a, a2, b2) - beta_binomial_logpmf(k, a, al, be))
    assert math.isclose(d, expect, rel_tol=1e-9, abs_tol=1e-9)


def test_sampler_follows_the_law():
    on = ProductionParameters(makes_alpha={"K2": 10.0, "K3": 70.0, "Kf": 15.0}, makes_beta={"K2": 10.0, "K3": 130.0, "Kf": 5.0}, makes_gamma={"K2": 0.0, "K3": 0.5, "Kf": 0.0},
                              rates={**dict(zip(production.RATE_NAMES, (9.0, 6.0, 4.0, 1.5, 4.0, 3.0, 1.0, 0.6, 2.0, 3.0)))})
    rng = np.random.default_rng(1); few, many = [], []
    for _ in range(3000):
        c = production.sample(600.0, 30, on, rng)
        if c["A3"] > 0:
            (few if c["A3"] < 80 else many).append((c["K3"], c["A3"]))
    pct = lambda rows: sum(k for k, _ in rows) / sum(a for _, a in rows)   # noqa: E731
    assert len(few) > 100 and len(many) > 100 and pct(many) > pct(few) + 0.02


def test_heads_carry_three_scalars_only_when_asked():
    plain, vol = OutcomeHeads(), OutcomeHeads(volume_law=True)
    assert "makes_gamma" not in plain.state_dict() and "makes_gamma" in vol.state_dict() and "makes_center" not in vol.state_dict()
    u = torch.zeros(4, plain.linear.in_features)
    assert "makes_gamma" not in plain(u)
    out = vol(u)
    assert tuple(out["makes_gamma"].shape) == (4, 3) and float(out["makes_gamma"].abs().max()) == 0.0
    assert torch.allclose(out["makes_center"][0], torch.tensor([VOLUME_CENTER[n] for n in MAKE_ATTEMPTS], dtype=torch.float64))
    e = expand_parameters({k: v.detach() for k, v in out.items()}, 4)
    assert "makes_gamma" in e and "makes_center" in e
    out["makes_alpha"].sum().backward(); assert vol.makes_gamma.grad is None or float(vol.makes_gamma.grad.abs().sum()) == 0.0


# ---- through the season likelihood ------------------------------------------------------------------------------------
from fpp.model.torch_likelihood import DTYPE, DifferentiableSeasonLikelihood   # noqa: E402
from tests.test_vectorized_likelihood import _batch, _row_parameters          # noqa: E402
from fpp.model.production import COUNT_NAMES                                   # noqa: E402


def _with_law(params: dict, gamma: float) -> dict:
    B = params["makes_alpha"].shape[0]
    g = torch.full((B, 3), gamma, dtype=DTYPE, requires_grad=True)
    c = torch.tensor([VOLUME_CENTER[n] for n in MAKE_ATTEMPTS], dtype=DTYPE).expand(B, 3)
    return {**params, "makes_gamma": g, "makes_center": c}


def test_season_likelihood_zero_gamma_equals_no_law_on_both_paths():
    batch = _batch(20260901, False)
    for vectorized in (True, False):
        lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=16, vectorized=vectorized)
        base, _ = lik.log_prob(batch, params=_row_parameters(len(batch), 7))
        zero, _ = lik.log_prob(batch, params=_with_law(_row_parameters(len(batch), 7), 0.0))
        ok = torch.isfinite(base)
        assert bool((torch.isfinite(zero) == ok).all()) and float((base[ok] - zero[ok]).abs().max()) < 1e-10


def test_season_likelihood_law_changes_only_the_makes_factor_and_paths_agree():
    batch = _batch(20260902, True); out = []
    for vectorized in (True, False):
        lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=16, vectorized=vectorized)
        p0 = _row_parameters(len(batch), 7); p1 = _with_law(_row_parameters(len(batch), 7), 0.3)
        base, _ = lik.log_prob(batch, params=p0); law, _ = lik.log_prob(batch, params=p1)
        ok = torch.isfinite(base) & torch.isfinite(law); law[ok].sum().backward()
        out.append((base.detach(), law.detach(), ok, p1["makes_gamma"].grad.clone()))
        # expected change: the makes factor alone, at the realized attempts
        idx = {n: i for i, n in enumerate(COUNT_NAMES)}; expect = torch.zeros_like(base.detach())
        for j, (make, attempt) in enumerate(MAKE_ATTEMPTS.items()):
            k, a = batch.counts[:, idx[make]].to(DTYPE), batch.counts[:, idx[attempt]].to(DTYPE)
            al, be = p0["makes_alpha"][:, j].detach(), p0["makes_beta"][:, j].detach()
            a2, b2 = volume_makes(al, be, a, torch.tensor(0.3, dtype=DTYPE), torch.tensor(VOLUME_CENTER[make], dtype=DTYPE))
            expect = expect + beta_binomial_logpmf(k, a, a2, b2) - beta_binomial_logpmf(k, a, al, be)
        played = ok & (batch.games > 0)
        assert float(((law.detach() - base.detach())[played] - expect[played]).abs().max()) < 1e-8
        assert float(p1["makes_gamma"].grad.abs().sum()) > 0.0
    (b0, l0, ok0, g0), (b1, l1, ok1, g1) = out
    assert bool((ok0 == ok1).all()) and float((l0[ok0] - l1[ok0]).abs().max()) < 1e-9
    assert float((g0 - g1).abs().max()) / (float(g1.abs().max()) + 1.0) < 1e-8
