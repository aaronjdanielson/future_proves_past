"""D-147: the linked season law. Off (links absent or zero) it is the law of every earlier run, exactly; on, the
differentiable likelihood, the reference log-probability and the sampler agree; the minutes share's mean moves with the
season's appearances and starts, each per-40 rate with minutes per game; the heads carry twelve learned scalars that
receive gradients; the per-row parameters reach the sampler and the walk-forward loader."""
import math

import numpy as np
import torch

from fpp.experiments.report import row_parameters
from fpp.model import production
from fpp.model.distributions import (MINUTES_SHAPE_FLOOR, SeasonParameters, linked_minutes_shapes)
from fpp.model.likelihood import SeasonModel
from fpp.model.production import RATE_NAMES, ProductionParameters
from fpp.model.torch_likelihood import (DTYPE, DifferentiableSeasonLikelihood, InterceptOnlySeasonModel, SeasonBatch,
                                        expand_parameters)
from fpp.model.torch_likelihood import linked_minutes_shapes as linked_minutes_shapes_t
from fpp.model.tower import ARCHITECTURE_DEFAULTS, ARCHITECTURE_KEYS, PARAMETER_FLOORS, OutcomeHeads, ReferenceTower

SCHEDULE = 30
COUNTS = {"A2": 80, "K2": 41, "A3": 60, "K3": 22, "Af": 30, "Kf": 21, "ORB": 20, "DRB": 60, "AST": 30, "STL": 10, "BLK": 5, "TOV": 25, "PF": 30}
GAMMA = dict(zip(RATE_NAMES, (0.4, 0.3, 0.5, -0.2, 0.1, 0.35, 0.0, -0.1, 0.2, -0.3)))


def _linked(b_g=0.9, b_j=0.6, gamma=None) -> SeasonParameters:
    return SeasonParameters(minutes_link_games=b_g, minutes_link_starts=b_j,
                            production=ProductionParameters(rate_gamma=gamma or GAMMA))


def test_zero_links_are_the_earlier_law_exactly():
    assert linked_minutes_shapes(2.5, 2.0, 12, 3, 30, 0.0, 0.0) == (2.5, 2.0)
    base, explicit = SeasonParameters(), _linked(0.0, 0.0, dict.fromkeys(RATE_NAMES, 0.0))
    assert not explicit.minutes_linked and explicit.minutes_shapes(12, 3, 30) == (2.5, 2.0)
    assert production.log_prob(COUNTS, 600.0, 30, base.production) == production.log_prob(COUNTS, 600.0, 30, explicit.production)
    rng = np.random.default_rng(3)
    for _ in range(5):
        o = SeasonModel(base).sample(SCHEDULE, rng)
        assert SeasonModel(base).log_prob(o, SCHEDULE) == SeasonModel(explicit).log_prob(o, SCHEDULE)
    assert "linked_law" not in ARCHITECTURE_DEFAULTS and "linked_law" in ARCHITECTURE_KEYS
    from tests.test_tower import STATIC_VOCAB, VOCAB
    assert "linked_law" not in ReferenceTower(VOCAB, STATIC_VOCAB, SeasonParameters()).architecture   # unchanged manifests without it
    assert ReferenceTower(VOCAB, STATIC_VOCAB, SeasonParameters(), linked_law=True).architecture["linked_law"] is True
    assert MINUTES_SHAPE_FLOOR == PARAMETER_FLOORS["alpha_m"] == PARAMETER_FLOORS["beta_m"]


def test_minutes_shapes_keep_concentration_and_move_with_games_and_starts():
    p = _linked()
    lo, mid, hi = p.minutes_shapes(4, 0, SCHEDULE), p.minutes_shapes(22, 8, SCHEDULE), p.minutes_shapes(28, 24, SCHEDULE)
    assert math.isclose(sum(mid), 4.5, rel_tol=1e-12) and math.isclose(sum(lo), 4.5, rel_tol=1e-12)   # concentration kept off the floor
    assert lo[0] / sum(lo) < 2.5 / 4.5 < mid[0] / sum(mid) < hi[0] / sum(hi)
    assert min(hi) == MINUTES_SHAPE_FLOOR                                                          # at the extreme a shape sits on the floor
    at_centre = linked_minutes_shapes(2.5, 2.0, 20, 5, 29, 0.9, 0.6)   # (20.5/30, 5.5/21): close to the centring fractions
    assert abs(at_centre[0] / 4.5 - 2.5 / 4.5) < 0.05
    floor = linked_minutes_shapes(0.6, 0.6, 0, 0, 40, 3.0, 3.0)
    assert min(floor) >= MINUTES_SHAPE_FLOOR


def test_tensor_and_reference_minutes_shapes_agree():
    rng = np.random.default_rng(0); n = 200
    al, be = rng.uniform(0.25, 20, n), rng.uniform(0.25, 20, n)
    s = rng.integers(20, 40, n); g = np.array([rng.integers(0, k + 1) for k in s]); j = np.array([rng.integers(0, k + 1) for k in g])
    link = rng.normal(0, 1, (n, 2))
    t = lambda v: torch.tensor(v, dtype=torch.float64)   # noqa: E731
    ta, tb = linked_minutes_shapes_t(t(al), t(be), torch.tensor(g), torch.tensor(j), torch.tensor(s), t(link))
    ref = np.array([linked_minutes_shapes(a, b, int(gg), int(jj), int(ss), lg, ls) for a, b, gg, jj, ss, (lg, ls) in zip(al, be, g, j, s, link)])
    assert np.allclose(ta.numpy(), ref[:, 0], rtol=1e-10) and np.allclose(tb.numpy(), ref[:, 1], rtol=1e-10)
    assert float(ta.min()) >= MINUTES_SHAPE_FLOOR and float(tb.min()) >= MINUTES_SHAPE_FLOOR


def _params_dict(p: SeasonParameters, B: int) -> dict:
    c = expand_parameters(InterceptOnlySeasonModel(p).constrained(), B)
    c = {k: v.detach().clone() for k, v in c.items()}
    c["minutes_link"] = torch.tensor([[p.minutes_link_games, p.minutes_link_starts]], dtype=DTYPE).expand(B, -1).clone()
    c["rate_gamma"] = torch.tensor([[p.production.rate_gamma[n] for n in RATE_NAMES]], dtype=DTYPE).expand(B, -1).clone()
    return c


def test_torch_likelihood_matches_reference_under_links():
    p = _linked()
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
    # and the links matter: the unlinked law scores the same seasons differently
    unlinked = np.array([SeasonModel(SeasonParameters()).log_prob(o, SCHEDULE) for o in outcomes])
    assert np.max(np.abs(unlinked[fin] - ref[fin])) > 0.1


def test_vectorized_and_loop_production_agree_under_links():
    p = _linked()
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


def test_sampler_follows_the_links():
    rng = np.random.default_rng(11)
    base = SeasonParameters(participation_probability=0.97, games_alpha=1.2, games_beta=0.8, minutes_alpha=2.5, minutes_beta=3.0)

    def draws(p, n=4000):
        rows = []
        for _ in range(n):
            o = SeasonModel(p).sample(SCHEDULE, rng)
            if o.games > 0 and o.recorded_minutes > 0:
                rows.append((o.games / SCHEDULE, o.recorded_minutes / (40.0 * o.games), o.counts["A2"] / o.recorded_minutes * 40.0))
        return np.array(rows)

    off = draws(base)
    on = draws(SeasonParameters(**{**base.__dict__, "minutes_link_games": 1.0, "minutes_link_starts": 0.0,
                                   "production": ProductionParameters(rate_gamma={**dict.fromkeys(RATE_NAMES, 0.0), "A2": 0.6})}))
    assert abs(np.corrcoef(off[:, 0], off[:, 1])[0, 1]) < 0.06
    assert np.corrcoef(on[:, 0], on[:, 1])[0, 1] > 0.2
    hi, lo = on[:, 1] > np.quantile(on[:, 1], 0.75), on[:, 1] < np.quantile(on[:, 1], 0.25)
    assert on[hi, 2].mean() > on[lo, 2].mean() * 1.2               # attempts per 40 rise with minutes per game
    hi0, lo0 = off[:, 1] > np.quantile(off[:, 1], 0.75), off[:, 1] < np.quantile(off[:, 1], 0.25)
    assert abs(off[hi0, 2].mean() / off[lo0, 2].mean() - 1.0) < 0.1


def test_links_receive_gradients():
    heads = OutcomeHeads(linked_law=True)
    assert sum(x.numel() for x in heads.parameters()) - sum(x.numel() for x in OutcomeHeads().parameters()) == 12
    rng = np.random.default_rng(2)
    outcomes = [SeasonModel(_linked()).sample(SCHEDULE, rng) for _ in range(16)]
    batch = SeasonBatch.from_outcomes(outcomes, SCHEDULE)
    params = heads(torch.zeros(len(outcomes), 32, dtype=torch.float32))
    assert float(params["rate_gamma"].min()) >= production.RATE_GAMMA_MIN
    lp, _ = DifferentiableSeasonLikelihood(None, quadrature_nodes=16).log_prob(batch, params=params)
    lp[torch.isfinite(lp)].sum().backward()
    assert float(heads.minutes_link.grad.abs().sum()) > 0 and float(heads.rate_gamma.grad.abs().sum()) > 0


def test_row_parameters_and_loader_carry_the_links():
    B = 3
    params = {k: v.numpy() for k, v in _params_dict(_linked(), B).items()}
    sp = row_parameters(params, 1)
    assert sp.minutes_link_games == 0.9 and sp.minutes_link_starts == 0.6
    assert dict(sp.production.rate_gamma) == GAMMA
    unlinked = row_parameters({k: v for k, v in params.items() if k not in ("minutes_link", "rate_gamma")}, 1)
    assert not unlinked.minutes_linked and set(unlinked.production.rate_gamma.values()) == {0.0}
    import sys
    from pathlib import Path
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
    assert "minutes_link" in s["params"] and "rate_gamma" in s["params"]
    assert row_parameters({k: v.numpy() for k, v in s["params"].items()}, 0).minutes_link_games == 0.9
