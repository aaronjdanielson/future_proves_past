"""D-141: the empirical-Bayes, sufficient-statistic shooting summary (after Daly-Grafstein & Bornn 2019)."""
from __future__ import annotations

import numpy as np
import torch

from fpp.model import features as F
from fpp.model.tower import ARCHITECTURE_DEFAULTS, EB_PRIOR_MEANS, EB_PRIOR_STRENGTH, ChannelPool, ReferenceTower


def _channel(shots: np.ndarray, present: bool = True) -> F.Channel:
    n = len(shots)
    nf = len(F.FIELD_NAMES)
    return F.Channel(np.zeros((n, nf), np.float32), np.ones((n, nf), bool), np.zeros((n, len(F.CATEGORICAL)), np.int32),
                     np.zeros((n, len(F.CLOCK_NAMES)), np.float32), np.ones(n, np.float32), np.zeros(n, np.float32),
                     np.zeros(n, np.int32), np.arange(n, dtype=np.int32), np.zeros(len(F.EVIDENCE_NAMES), np.float32), present,
                     shots=shots.astype(np.float32))


def test_off_by_default_and_input_width():
    assert ARCHITECTURE_DEFAULTS["eb_shooting"] is False
    plain, eb = ChannelPool(), ChannelPool(eb_shooting=True)
    assert eb.fusion[0].in_features == plain.fusion[0].in_features + 9
    assert not hasattr(plain, "eb_mean_logit")                 # earlier runs' state dicts load unchanged


def test_prior_initialisation():
    mu, kappa = ChannelPool(eb_shooting=True).eb_prior()
    assert torch.allclose(mu, torch.tensor(EB_PRIOR_MEANS), atol=1e-6)
    assert torch.allclose(kappa, torch.full((3,), EB_PRIOR_STRENGTH), atol=1e-5)


def test_posterior_mean_from_totals_and_exclusions():
    # game 1: 4/8 twos, 3/9 threes, 5/6 FT; game 2: 2/4, 1/3, unknown FT; game 3 is padding (invalid) with large counts
    shots = np.array([[8, 4, 9, 3, 6, 5], [4, 2, 3, 1, np.nan, np.nan]], dtype=np.float32)
    batch = F._pad_channel([_channel(shots), _channel(np.zeros((0, 6)), present=False)])
    batch["shots"] = torch.cat([batch["shots"], torch.full((2, 1, 6), 99.0)], dim=1)
    batch["shots_known"] = torch.cat([batch["shots_known"], torch.ones(2, 1, 3, dtype=torch.bool)], dim=1)
    batch["valid"] = torch.cat([batch["valid"], torch.zeros(2, 1, dtype=torch.bool)], dim=1)
    pool = ChannelPool(eb_shooting=True)
    feats = pool.eb_features(batch)
    mu, kappa = pool.eb_prior()
    A = torch.tensor([12.0, 12.0, 6.0]); K = torch.tensor([6.0, 4.0, 5.0])      # FT of game 2 unknown: skipped
    p = (K + kappa * mu) / (A + kappa)
    assert torch.allclose(feats[0, :3], 10 * (p - mu), atol=1e-5)
    assert torch.allclose(feats[0, 6:], torch.log1p(A) / 3, atol=1e-6)
    sd = torch.sqrt(p * (1 - p) / (A + kappa + 1))
    assert torch.allclose(feats[0, 3:6], 10 * sd, atol=1e-5)
    assert torch.allclose(feats[1, :3], torch.zeros(3), atol=1e-6)            # no games: posterior = prior


def test_makes_clamped_to_attempts():
    shots = np.array([[2, 5, 1, 4, 0, 3]], dtype=np.float32)                   # corrupt rows: makes above attempts
    pool = ChannelPool(eb_shooting=True)
    feats = pool.eb_features(F._pad_channel([_channel(shots)]))
    mu, kappa = pool.eb_prior()
    A = torch.tensor([2.0, 1.0, 0.0])
    p = (A + kappa * mu) / (A + kappa)                                          # makes = attempts after clamping
    assert torch.allclose(feats[0, :3], 10 * (p - mu), atol=1e-5)


def test_counts_recovered_from_log1p_fields():
    counts = np.arange(0, 600, dtype=np.float64)
    stored = np.log1p(counts).astype(np.float32)                                # how the game store keeps box counts
    assert np.array_equal(np.rint(np.expm1(stored.astype(np.float64))), counts)
    assert np.isnan(np.rint(np.expm1(np.float32(np.nan))))


def test_drop_games_keeps_shots_aligned():
    shots = np.array([[i, i // 2, i, i // 3, i, i // 2] for i in range(1, 11)], dtype=np.float32)
    ex = F.Example("u", "-", (), _channel(shots), _channel(np.zeros((0, 6)), present=False), np.zeros(1, np.float32),
                   np.zeros(1, bool), np.zeros(1, np.int64), np.zeros(1, np.float32), np.zeros(1, bool), {})
    thinned = F.drop_games(ex, 0.5, np.random.default_rng(0))
    kept = thinned.intl.order
    assert len(kept) < 10 and np.array_equal(thinned.intl.shots, shots[kept])


def test_gradients_reach_the_prior_and_absent_channels_ignore_it():
    torch.manual_seed(0)
    pool = ChannelPool(eb_shooting=True)
    shots = np.array([[10, 5, 20, 7, 8, 6]], dtype=np.float32)
    ch = F._pad_channel([_channel(shots), _channel(np.zeros((0, 6)), present=False)])
    e = torch.randn(2, ch["valid"].shape[1], pool.width)
    out = pool(e, ch)
    # A random projection, not a plain sum: the fusion ends in a LayerNorm whose outputs sum to its bias at initialization,
    # so the gradient of their sum is zero up to rounding (review 2026-11-27, verification note).
    (out[0] * torch.randn(out.shape[-1], generator=torch.Generator().manual_seed(1))).sum().backward()
    assert pool.eb_mean_logit.grad is not None and pool.eb_mean_logit.grad.abs().sum() > 0
    assert pool.eb_strength_raw.grad is not None and pool.eb_strength_raw.grad.abs().sum() > 0
    assert torch.allclose(out[1], pool.empty)                                  # an empty channel is the learned empty vector


def test_tower_records_the_flag():
    t = ReferenceTower([3] * len(F.CATEGORICAL), [3] * len(F.STATIC_CATEGORICAL_V8), eb_shooting=True)
    assert t.architecture["eb_shooting"] is True and t.pool_intl.eb_shooting and t.pool_ncaa.eb_shooting
    assert ReferenceTower([3] * len(F.CATEGORICAL), [3] * len(F.STATIC_CATEGORICAL_V8)).architecture["eb_shooting"] is False
