"""D-147 amendment: the conditional season law. Off (keys absent, or zero coefficients) it is the law of every earlier run;
on, the differentiable likelihood, the SciPy reference and the sampler agree; starts move with appearances, the minutes
share with appearances and starts, each per-40 rate with minutes per game; the coefficient map starts at zero and
receives gradients; the per-row coefficients reach the sampler and the walk-forward loader; the 09:30 linked law and this
law are exclusive."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from fpp.experiments.report import row_parameters
from fpp.model import conditional_law as CL
from fpp.model import production
from fpp.model.distributions import SeasonParameters
from fpp.model.likelihood import SeasonModel
from fpp.model.production import RATE_NAMES, ProductionParameters
from fpp.model.torch_likelihood import (DTYPE, DifferentiableSeasonLikelihood, InterceptOnlySeasonModel, SeasonBatch,
                                        expand_parameters)
from fpp.model.tower import ARCHITECTURE_DEFAULTS, ARCHITECTURE_KEYS, PARAMETER_FLOORS, OutcomeHeads, ReferenceTower

SCHEDULE = 30
COUNTS = {"A2": 80, "K2": 41, "A3": 60, "K3": 22, "Af": 30, "Kf": 21, "ORB": 20, "DRB": 60, "AST": 30, "STL": 10, "BLK": 5, "TOV": 25, "PF": 30}
STARTS_T = ((-0.6, -0.2, 0.3, 0.7, 0.4), (0.2, 0.0, -0.1, 0.3, -0.2))
MINUTES_T = ((-1.0, -0.5, 0.4, 0.8, -0.2, 0.0, 0.3, 0.6, -0.5, 0.4, 0.3),
             (0.3, 0.1, -0.2, 0.2, 0.0, 0.1, -0.1, 0.2, 0.2, -0.3, 0.1))
RATES_T = {n: tuple(v) for n, v in zip(RATE_NAMES, np.round(np.random.default_rng(147).normal(0, 0.35, (10, 4)), 3).tolist())}
ZERO_S, ZERO_M = ((0.0,) * 5,) * 2, ((0.0,) * 11,) * 2
ZERO_R = {n: (0.0,) * 4 for n in RATE_NAMES}


def _conditional(base: SeasonParameters | None = None, starts=STARTS_T, minutes=MINUTES_T, rates=None) -> SeasonParameters:
    base = base or SeasonParameters()
    prod = ProductionParameters(**{**{k: dict(getattr(base.production, k)) for k in ("rates", "dispersions", "makes_alpha", "makes_beta")},
                                   "rates_conditional": rates or RATES_T})
    return SeasonParameters(**{**base.__dict__, "starts_conditional": starts, "minutes_conditional": minutes, "production": prod})


def _params_dict(p: SeasonParameters, B: int) -> dict:
    c = expand_parameters(InterceptOnlySeasonModel(p).constrained(), B)
    c = {k: v.detach().clone() for k, v in c.items()}
    if p.starts_conditional is not None:
        c["cond_starts"] = torch.tensor(p.starts_conditional, dtype=DTYPE).expand(B, -1, -1).clone()
        c["cond_minutes"] = torch.tensor(p.minutes_conditional, dtype=DTYPE).expand(B, -1, -1).clone()
        c["cond_rates"] = torch.tensor([p.production.rates_conditional[n] for n in RATE_NAMES], dtype=DTYPE).expand(B, -1, -1).clone()
    return c


def test_basis_and_features():
    assert CL.N_COEFFICIENTS == 72 and CL.SHIFT_BOUND == 3.0
    assert CL.hats(0.5) == (0.0, 0.0, 0.0, 0.0)                       # the heads' own parameters are the values at 0.5
    assert CL.hats(0.0) == (1.0, 0.0, 0.0, 0.0) and CL.hats(1.0) == (0.0, 0.0, 0.0, 1.0)
    assert CL.hats(-3.0) == CL.hats(0.0) and CL.hats(7.0) == CL.hats(1.0)
    for x in np.linspace(0, 1, 41):                                  # the four hats and the omitted one sum to one
        assert math.isclose(sum(CL.hats(x)) + max(0.0, 1 - abs(x - 0.5) / 0.25), 1.0, abs_tol=1e-12)
    assert CL.minutes_features(30, 0, 30)[-3:] == (1.0, 0.0, 1.0)      # never started, every game
    assert CL.minutes_features(12, 12, 30)[-3:] == (0.0, 1.0, 0.0)     # started every appearance
    assert CL.starts_features(30, 30)[-1] == 1.0 and CL.starts_features(29, 30)[-1] == 0.0
    rng = np.random.default_rng(0); n = 300
    s = rng.integers(1, 40, n); g = np.array([rng.integers(0, k + 1) for k in s]); j = np.array([rng.integers(0, k + 1) for k in g])
    g[:5], j[:5] = s[:5], 0                                          # boundary rows included
    tm = CL.minutes_features_t(torch.tensor(g), torch.tensor(j), torch.tensor(s)).numpy()
    ts = CL.starts_features_t(torch.tensor(g), torch.tensor(s)).numpy()
    assert np.allclose(tm, [CL.minutes_features(int(a), int(b), int(c)) for a, b, c in zip(g, j, s)], atol=1e-14)
    assert np.allclose(ts, [CL.starts_features(int(a), int(c)) for a, c in zip(g, s)], atol=1e-14)
    m = rng.uniform(0, 50, (n, 3)) * np.maximum(g, 1)[:, None]
    coef = rng.normal(0, 1, (n, 10, 4))
    tr = CL.rate_shift_t(torch.tensor(m), torch.tensor(g), torch.tensor(coef)).numpy()
    ref = np.array([[[CL.shift(coef[b, r], CL.rate_features(m[b, k], int(g[b]))) for r in range(10)] for k in range(3)] for b in range(n)])
    assert np.allclose(tr, ref, atol=1e-12) and np.abs(tr).max() <= CL.SHIFT_BOUND


def test_shifted_shapes_tensor_and_reference_agree():
    assert CL.shifted_shapes(2.5, 2.0, 0.0, 0.0, 0.25) == (2.5, 2.0)    # zero shifts: the inputs exactly
    a, b = CL.shifted_shapes(2.5, 2.0, 0.7, math.log(2.0), 0.25)
    assert math.isclose(a + b, 9.0, rel_tol=1e-12) and a / (a + b) > 2.5 / 4.5   # concentration doubled off the floor, mean up
    rng = np.random.default_rng(1); n = 400
    al, be = rng.uniform(0.25, 20, n), rng.uniform(0.25, 20, n)
    ms, ks = rng.uniform(-3, 3, n), rng.uniform(-3, 3, n)
    t = lambda v: torch.tensor(v, dtype=torch.float64)   # noqa: E731
    ta, tb = CL.shifted_shapes_t(t(al), t(be), t(ms), t(ks), 0.25)
    ref = np.array([CL.shifted_shapes(*row, 0.25) for row in zip(al, be, ms, ks)])
    assert np.allclose(ta.numpy(), ref[:, 0], rtol=1e-10) and np.allclose(tb.numpy(), ref[:, 1], rtol=1e-10)
    assert float(torch.minimum(ta, tb).min()) >= 0.25
    za, zb = CL.shifted_shapes_t(t(al), t(be), t(np.zeros(n)), t(np.zeros(n)), 0.25)   # zero shift: the inputs to rounding
    assert np.allclose(za.numpy(), al, rtol=1e-12) and np.allclose(zb.numpy(), be, rtol=1e-12)
    assert CL.STARTS_SHAPE_FLOOR == PARAMETER_FLOORS["alpha_j"] == PARAMETER_FLOORS["beta_j"]
    assert CL.MINUTES_SHAPE_FLOOR == PARAMETER_FLOORS["alpha_m"] == PARAMETER_FLOORS["beta_m"]


def test_zero_coefficients_are_the_earlier_law():
    base, zero = SeasonParameters(), _conditional(starts=ZERO_S, minutes=ZERO_M, rates=ZERO_R)
    assert zero.starts_shapes(12, SCHEDULE) == (base.starts_alpha, base.starts_beta)
    assert zero.minutes_shapes(12, 3, SCHEDULE) == (base.minutes_alpha, base.minutes_beta)
    assert production.log_prob(COUNTS, 600.0, 30, base.production) == production.log_prob(COUNTS, 600.0, 30, zero.production)
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(20):                                              # the same random stream gives the same seasons
        o1, o2 = SeasonModel(base).sample(SCHEDULE, r1), SeasonModel(zero).sample(SCHEDULE, r2)
        assert o1 == o2
        assert SeasonModel(base).log_prob(o1, SCHEDULE) == SeasonModel(zero).log_prob(o1, SCHEDULE)
    rng = np.random.default_rng(4)
    outcomes = [SeasonModel(base).sample(SCHEDULE, rng) for _ in range(30)]
    batch = SeasonBatch.from_outcomes(outcomes, SCHEDULE)
    lik = DifferentiableSeasonLikelihood(None, quadrature_nodes=16)
    with torch.no_grad():
        off, _ = lik.log_prob(batch, params=_params_dict(base, len(outcomes)))
        on, _ = lik.log_prob(batch, params=_params_dict(zero, len(outcomes)))
    fin = torch.isfinite(off)
    assert bool((fin == torch.isfinite(on)).all()) and torch.allclose(off[fin], on[fin], rtol=1e-12, atol=1e-10)


def test_architecture_key_recorded_only_when_on_and_heads_start_at_the_reference():
    from tests.test_tower import STATIC_VOCAB, VOCAB
    assert "conditional_law" not in ARCHITECTURE_DEFAULTS and "conditional_law" in ARCHITECTURE_KEYS
    assert "conditional_law" not in ReferenceTower(VOCAB, STATIC_VOCAB, SeasonParameters()).architecture
    tower = ReferenceTower(VOCAB, STATIC_VOCAB, SeasonParameters(), conditional_law=True)
    assert tower.architecture["conditional_law"] is True and tower.heads.cond is not None
    tower.reset_heads(SeasonParameters())
    assert tower.heads.cond is not None and float(tower.heads.cond.weight.detach().abs().sum()) == 0.0
    torch.manual_seed(0)
    plain, cond = OutcomeHeads(), OutcomeHeads(conditional_law=True)
    cond.linear.load_state_dict(plain.linear.state_dict())
    u = torch.randn(8, 32)
    p0, p1 = plain(u), cond(u)
    assert set(p1) - set(p0) == set(CL.SHAPES)
    assert all(tuple(p1[k].shape) == (8, *CL.SHAPES[k]) and float(p1[k].abs().max()) == 0.0 for k in CL.SHAPES)
    assert all(torch.equal(p0[k], p1[k]) for k in p0)


def test_exclusive_with_the_linked_law_and_complete_keys():
    with pytest.raises(ValueError):
        OutcomeHeads(linked_law=True, conditional_law=True)
    with pytest.raises(ValueError):
        SeasonParameters(minutes_link_games=0.5, starts_conditional=STARTS_T, minutes_conditional=MINUTES_T)
    with pytest.raises(ValueError):
        SeasonParameters(starts_conditional=STARTS_T)                  # both tables or neither
    with pytest.raises(ValueError):
        ProductionParameters(rate_gamma={**dict.fromkeys(RATE_NAMES, 0.0), "A2": 0.3}, rates_conditional=RATES_T)
    with pytest.raises(ValueError):
        SeasonParameters(starts_conditional=((0.0,) * 4,) * 2, minutes_conditional=MINUTES_T)   # wrong shape
    c = _params_dict(_conditional(), 4)
    del c["cond_rates"]
    with pytest.raises(ValueError):
        expand_parameters(c, 4)


def test_torch_likelihood_matches_reference_under_the_law():
    p = _conditional()
    rng = np.random.default_rng(20261121)
    outcomes = [SeasonModel(p).sample(SCHEDULE, rng) for _ in range(40)]
    ref = np.array([SeasonModel(p).log_prob(o, SCHEDULE) for o in outcomes])
    batch = SeasonBatch.from_outcomes(outcomes, SCHEDULE)
    with torch.no_grad():
        ours, _ = DifferentiableSeasonLikelihood(None, quadrature_nodes=32).log_prob(batch, params=_params_dict(p, len(outcomes)))
    ours = ours.numpy()
    assert np.all(np.isfinite(ours) == np.isfinite(ref))
    fin = np.isfinite(ref)
    assert fin.sum() >= 30 and np.max(np.abs(ours[fin] - ref[fin])) < 2e-4
    plain = np.array([SeasonModel(SeasonParameters()).log_prob(o, SCHEDULE) for o in outcomes])   # and the law matters
    assert np.max(np.abs(plain[fin] - ref[fin])) > 0.1


def _row_dict(ps: list) -> dict:
    """Per-row parameters: each row its own heads and coefficient tables."""
    cs = [expand_parameters(InterceptOnlySeasonModel(p).constrained(), 1) for p in ps]
    c = {k: torch.cat([x[k].detach() for x in cs]) for k in cs[0]}
    c["cond_starts"] = torch.tensor([p.starts_conditional for p in ps], dtype=DTYPE)
    c["cond_minutes"] = torch.tensor([p.minutes_conditional for p in ps], dtype=DTYPE)
    c["cond_rates"] = torch.tensor([[p.production.rates_conditional[n] for n in RATE_NAMES] for p in ps], dtype=DTYPE)
    return c


def test_per_row_coefficients_and_schedules_match_the_reference():
    """Each row its own heads, coefficients (a third large enough to saturate the bound) and schedule, boundary rows
    included: coefficients must reach their own rows, in the likelihood and through row_parameters."""
    from fpp.model.production import COUNT_NAMES
    rng = np.random.default_rng(7)
    base = SeasonParameters(participation_probability=0.95, games_alpha=1.5, games_beta=0.7)
    rows, outcomes, schedules = [], [], []
    for i in range(40):
        sc = 3.0 if i % 3 == 0 else 0.6
        p = SeasonParameters(**{**base.__dict__, "starts_alpha": float(rng.uniform(0.1, 3)), "starts_beta": float(rng.uniform(0.1, 3)),
                                "minutes_alpha": float(rng.uniform(0.3, 4)), "minutes_beta": float(rng.uniform(0.3, 4)),
                                "starts_conditional": rng.normal(0, sc, (2, 5)).tolist(), "minutes_conditional": rng.normal(0, sc, (2, 11)).tolist(),
                                "production": ProductionParameters(rates_conditional=dict(zip(RATE_NAMES, rng.normal(0, sc / 2, (10, 4)).tolist())))})
        s = int(rng.choice([1, 2, 5, 12, 30, 34]))
        rows.append(p); outcomes.append(SeasonModel(p).sample(s, rng)); schedules.append(s)
    c = _row_dict(rows)
    batch = SeasonBatch(torch.tensor([o.games for o in outcomes]), torch.tensor([o.starts for o in outcomes]),
                        torch.tensor([o.recorded_minutes for o in outcomes], dtype=DTYPE),
                        torch.tensor([[o.counts[n] for n in COUNT_NAMES] for o in outcomes]), torch.tensor(schedules), None, None)
    with torch.no_grad():
        ours = DifferentiableSeasonLikelihood(None, quadrature_nodes=48).log_prob(batch, params=c)[0].numpy()
    ref = np.array([SeasonModel(p).log_prob(o, s) for p, o, s in zip(rows, outcomes, schedules)])
    via_rows = np.array([SeasonModel(row_parameters({k: v.numpy() for k, v in c.items()}, i)).log_prob(o, s)
                         for i, (o, s) in enumerate(zip(outcomes, schedules))])
    fin = np.isfinite(ref)
    assert fin.sum() >= 35 and np.max(np.abs(ours[fin] - ref[fin])) < 2e-4 and np.max(np.abs(via_rows[fin] - ref[fin])) < 1e-10
    bd = [(o.games, o.starts, s) for o, s in zip(outcomes, schedules)]
    assert sum(g == s and g > 0 for g, j, s in bd) > 0 and sum(j == 0 and g > 0 for g, j, s in bd) > 0 and sum(j == g and g > 0 for g, j, s in bd) > 0
    shuffled = {k: v.flip(0) for k, v in c.items() if k in CL.SHAPES}                      # coefficients on the wrong rows score differently
    with torch.no_grad():
        wrong = DifferentiableSeasonLikelihood(None, quadrature_nodes=48).log_prob(batch, params={**c, **shuffled})[0].numpy()
    assert np.max(np.abs(wrong[fin] - ours[fin])) > 0.1


def test_observed_overtime_rows_keep_finite_gradients_under_the_law():
    p = _conditional()
    rng = np.random.default_rng(9)
    outcomes = [SeasonModel(p).sample(SCHEDULE, rng) for _ in range(24)]
    b = SeasonBatch.from_outcomes(outcomes, SCHEDULE)
    g = b.games
    over = torch.clamp(torch.ceil((b.recorded_minutes - 40.0 * g.to(DTYPE)) / 5.0), min=0).long()
    known = (torch.arange(len(outcomes)) % 2 == 0) & (g > 0)
    batch = SeasonBatch(b.games, b.starts, b.recorded_minutes, b.counts, b.schedule, over, known)
    heads = OutcomeHeads(conditional_law=True)
    params = heads(torch.randn(len(outcomes), 32, generator=torch.Generator().manual_seed(1)))
    lp, _ = DifferentiableSeasonLikelihood(None, quadrature_nodes=16).log_prob(batch, params=params)
    fin = torch.isfinite(lp)
    assert int(fin.sum()) >= 20
    lp[fin].sum().backward()
    assert all(bool(torch.isfinite(x.grad).all()) for x in heads.parameters() if x.grad is not None)
    assert float(heads.cond.bias.grad.abs().sum()) > 0


def test_sampling_at_the_floor_shapes_never_stops():
    """Shapes on the 0.25 floor (reachable through a concentration shift of -3) put mass within float resolution of the
    endpoints; every draw is kept strictly inside the support, none redrawn."""
    from fpp.model.distributions import latent_minutes_sample
    p = _conditional(SeasonParameters(minutes_alpha=2.5, minutes_beta=3.0, minutes_max_probability=0.0),
                     minutes=((0.0,) * 11, (-30.0,) * 11), starts=ZERO_S, rates=ZERO_R)   # tanh bound: shift -3
    assert p.minutes_shapes(20, 5, SCHEDULE) == (0.25, 0.25)
    rng = np.random.default_rng(0)
    draws = np.array([latent_minutes_sample(20, 0, p, rng, starts=5, schedule=SCHEDULE)[0] for _ in range(60000)])
    assert np.all((draws > 0) & (draws < 800.0))
    assert np.sum(draws == np.nextafter(800.0, 0.0)) + np.sum(draws == np.nextafter(0.0, 1.0)) >= 1   # the endpoint cases occurred


def test_vectorized_and_loop_production_agree_and_components_sum():
    p = _conditional()
    rng = np.random.default_rng(5)
    outcomes = [SeasonModel(p).sample(SCHEDULE, rng) for _ in range(20)]
    batch = SeasonBatch.from_outcomes(outcomes, SCHEDULE)
    vals = []
    for vectorized in (True, False):
        with torch.no_grad():
            lp, _ = DifferentiableSeasonLikelihood(None, quadrature_nodes=16, vectorized=vectorized).log_prob(batch, params=_params_dict(p, len(outcomes)))
        vals.append(lp.numpy())
    fin = np.isfinite(vals[0])
    assert np.allclose(vals[0][fin], vals[1][fin], rtol=1e-10, atol=1e-8)
    with torch.no_grad():
        comp = DifferentiableSeasonLikelihood(None, quadrature_nodes=16).log_prob_components(batch, params=_params_dict(p, len(outcomes)))
    tot = comp["total"].numpy()
    assert np.allclose(tot[fin], (comp["games"] + comp["starts"] + comp["rest"]).numpy()[fin], atol=1e-9)
    from fpp.model.distributions import beta_binomial_log_prob
    for i, o in enumerate(outcomes):                                 # the starts term is the conditional one
        if o.games > 0:
            assert math.isclose(float(comp["starts"][i]), beta_binomial_log_prob(o.starts, o.games, *p.starts_shapes(o.games, SCHEDULE)),
                                rel_tol=1e-9, abs_tol=1e-9)


def test_sampler_follows_the_law():
    rng = np.random.default_rng(11)
    base = SeasonParameters(participation_probability=0.97, games_alpha=1.2, games_beta=0.8, minutes_alpha=2.5, minutes_beta=3.0)

    def draws(p, n=4000):
        rows = []
        for _ in range(n):
            o = SeasonModel(p).sample(SCHEDULE, rng)
            if o.games > 0 and o.recorded_minutes > 0:
                rows.append((o.games / SCHEDULE, o.recorded_minutes / (40.0 * o.games), o.counts["A2"] / o.recorded_minutes * 40.0,
                             o.starts / o.games))
        return np.array(rows)

    rising = (-1.5, -0.8, 0.8, 1.5)
    on = draws(_conditional(base, starts=(rising + (0.0,), (0.0,) * 5), minutes=(rising + (0.0,) * 7, (0.0,) * 11),
                            rates={**ZERO_R, "A2": (-0.8, -0.4, 0.4, 0.8)}))
    off = draws(base)
    assert abs(np.corrcoef(off[:, 0], off[:, 1])[0, 1]) < 0.06 and abs(np.corrcoef(off[:, 0], off[:, 3])[0, 1]) < 0.06
    assert np.corrcoef(on[:, 0], on[:, 1])[0, 1] > 0.2                # minutes per appearance rise with appearances
    assert np.corrcoef(on[:, 0], on[:, 3])[0, 1] > 0.2                # starts rise with appearances
    hi, lo = on[:, 1] > np.quantile(on[:, 1], 0.75), on[:, 1] < np.quantile(on[:, 1], 0.25)
    assert on[hi, 2].mean() > on[lo, 2].mean() * 1.2                  # attempts per 40 rise with minutes per game
    hi0, lo0 = off[:, 1] > np.quantile(off[:, 1], 0.75), off[:, 1] < np.quantile(off[:, 1], 0.25)
    assert abs(off[hi0, 2].mean() / off[lo0, 2].mean() - 1.0) < 0.1


def test_coefficient_map_receives_gradients():
    heads = OutcomeHeads(conditional_law=True)
    assert sum(x.numel() for x in heads.parameters()) - sum(x.numel() for x in OutcomeHeads().parameters()) == 33 * 72
    rng = np.random.default_rng(2)
    outcomes = [SeasonModel(_conditional()).sample(SCHEDULE, rng) for _ in range(16)]
    batch = SeasonBatch.from_outcomes(outcomes, SCHEDULE)
    params = heads(torch.randn(len(outcomes), 32, generator=torch.Generator().manual_seed(0)))
    lp, _ = DifferentiableSeasonLikelihood(None, quadrature_nodes=16).log_prob(batch, params=params)
    lp[torch.isfinite(lp)].sum().backward()
    gw, gb = heads.cond.weight.grad, heads.cond.bias.grad            # [72, 32], [72]
    i = 0
    for name, (a, b) in CL.SHAPES.items():                           # every block of coefficients learns
        assert float(gb[i:i + a * b].abs().sum()) > 0 and float(gw[i:i + a * b].abs().sum()) > 0, name
        i += a * b


def test_row_parameters_and_loader_carry_the_law():
    B = 3
    params = {k: v.numpy() for k, v in _params_dict(_conditional(), B).items()}
    sp = row_parameters(params, 1)
    assert sp.starts_conditional == STARTS_T and sp.minutes_conditional == MINUTES_T
    assert dict(sp.production.rates_conditional) == RATES_T
    plain = row_parameters({k: v for k, v in params.items() if k not in CL.SHAPES}, 1)
    assert plain.starts_conditional is None and plain.production.rates_conditional is None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from calibrate_pair import load_season
    pre = "with__cal__"
    cache = {pre + k: v for k, v in params.items()}
    cache.update({pre + "y_games": np.array([10, 20, 0]), pre + "y_starts": np.array([2, 10, 0]), pre + "y_minutes": np.array([120.0, 500.0, 0.0]),
                  pre + "y_counts": np.zeros((B, 13), dtype=int), pre + "y_schedule": np.array([30, 30, 30]),
                  pre + "y_overtime": np.zeros(B), pre + "y_overtime_known": np.zeros(B, dtype=bool),
                  pre + "u_first_year": np.array([True, False, True]), pre + "u_intl_entrant": np.zeros(B, dtype=bool),
                  pre + "u_n_intl_games": np.zeros(B), pre + "u_n_national_games": np.zeros(B), pre + "u_prior_league": np.array(["hs"] * B),
                  pre + "u_season": np.array([2025] * B)})
    s = load_season(cache, "with", "cal")
    assert all(k in s["params"] for k in CL.SHAPES)
    assert row_parameters({k: v.numpy() for k, v in s["params"].items()}, 0).minutes_conditional == MINUTES_T
