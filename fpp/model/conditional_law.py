"""The conditional season law (D-147 amendment, 2026-11-21): factors of the season law depend on the quantities drawn
before them.

The season is drawn in the order appearances G | schedule S -> starts J | G -> overtime O | G -> latent minutes M* | G, O
-> counts | M*, G -> makes | attempts. Under the reference law every factor's parameters depend on the player
representation only. Here three factors also depend on what was drawn before them, through bounded shifts of their
parameters:

- starts given appearances: the beta-binomial's logit mean and log concentration move with h(G/S) and 1[G = S];
- the minutes share given appearances and starts: the Beta share's logit mean and log concentration move with h(G/S),
  h(J/G), 1[J = 0], 1[J = G] and 1[G = S];
- each per-40 rate given latent minutes per game: the log rate moves with h(M*/(40 G)).

h is a basis of piecewise-linear hats on [0, 1] with knots 0, 0.25, 0.5, 0.75 and 1, the hat at 0.5 left out (the heads'
own parameters are the values there). Each shift is s = B tanh(c . phi / B): zero coefficients give exactly zero shift and
its slope is 1 there. The coefficients c are produced per player-season by the network (a varying-coefficient model), with
the map initialized at zero, so a fit starts at the reference law.

The likelihood stays the exact chain rule: in training G, J, O and M are observed, so each factor is evaluated at the
observed upstream values; the sampler draws in the same order. Count families and their limits are unchanged.

This module holds the constants and the features, in a float scalar form (for the SciPy reference and the sampler) and a
torch form (for training), built from the same constants so that the two agree to rounding.
"""
from __future__ import annotations

from math import exp, isfinite, log, tanh
from typing import TYPE_CHECKING

if TYPE_CHECKING:                        # PyTorch is optional (review 2026-11-27): the float form serves the NumPy/SciPy model,
    import torch                         # which imports this module; the torch form imports it when first called

KNOTS = (0.0, 0.25, 0.75, 1.0)          # hats kept; the hat at 0.5 is left out
HAT_HALF_WIDTH = 0.25
SHIFT_BOUND = 3.0
N_RATES = 10                             # production.RATE_NAMES, in that order
STARTS_FEATURES = len(KNOTS) + 1         # h(G/S), 1[G = S]
MINUTES_FEATURES = 2 * len(KNOTS) + 3    # h(G/S), h(J/G), 1[J = 0], 1[J = G], 1[G = S]
RATE_FEATURES = len(KNOTS)               # h(M*/(L G))
SHAPES = {"cond_starts": (2, STARTS_FEATURES), "cond_minutes": (2, MINUTES_FEATURES), "cond_rates": (N_RATES, RATE_FEATURES)}
N_COEFFICIENTS = sum(a * b for a, b in SHAPES.values())        # 72
STARTS_SHAPE_FLOOR = 0.05                # tower.PARAMETER_FLOORS["alpha_j"], ["beta_j"]
MINUTES_SHAPE_FLOOR = 0.25               # tower.PARAMETER_FLOORS["alpha_m"], ["beta_m"]; where the quadrature was validated
_Q_BOUNDS = (1e-9, 1.0 - 1e-9)


# ----------------------------------------------------------------------------------------------- float (reference) form
def hats(x: float) -> tuple[float, ...]:
    x = min(max(float(x), 0.0), 1.0)
    return tuple(max(0.0, 1.0 - abs(x - k) / HAT_HALF_WIDTH) for k in KNOTS)


def starts_features(games: int, schedule: int) -> tuple[float, ...]:
    return hats(games / max(schedule, 1)) + (float(games == schedule),)


def minutes_features(games: int, starts: int, schedule: int) -> tuple[float, ...]:
    return (hats(games / max(schedule, 1)) + hats(starts / max(games, 1))
            + (float(starts == 0), float(starts == games), float(games == schedule)))


def rate_features(latent_minutes: float, games: int, regulation_minutes: float = 40.0) -> tuple[float, ...]:
    return hats(latent_minutes / (regulation_minutes * max(games, 1)))


def bounded(s: float) -> float:
    return SHIFT_BOUND * tanh(s / SHIFT_BOUND)


def shift(coefficients, features) -> float:
    return bounded(sum(float(c) * f for c, f in zip(coefficients, features)))


def shifted_shapes(alpha: float, beta: float, mean_shift: float, concentration_shift: float, floor: float) -> tuple[float, float]:
    """Beta shapes whose logit mean moves by ``mean_shift`` and log concentration by ``concentration_shift``; each shape
    keeps ``floor``. Zero shifts return the inputs exactly."""
    if mean_shift == 0.0 and concentration_shift == 0.0:
        return alpha, beta
    z = log(alpha) - log(beta) + mean_shift
    q = 1.0 / (1.0 + exp(-z)) if z > -700 else 0.0
    q = min(max(q, _Q_BOUNDS[0]), _Q_BOUNDS[1])
    kappa = (alpha + beta) * exp(concentration_shift)
    return max(q * kappa, floor), max((1.0 - q) * kappa, floor)


def check_coefficients(value, shape: tuple[int, int], name: str) -> tuple[tuple[float, ...], ...] | None:
    """A frozen, validated copy of a coefficient table (None stays None)."""
    if value is None:
        return None
    rows = tuple(tuple(float(v) for v in row) for row in value)
    if len(rows) != shape[0] or any(len(r) != shape[1] for r in rows) or not all(isfinite(v) for r in rows for v in r):
        raise ValueError(f"{name} must be a finite {shape[0]} x {shape[1]} table")
    return rows


# ------------------------------------------------------------------------------------------------------ torch form
def hats_t(x: torch.Tensor) -> torch.Tensor:
    """[..., len(KNOTS)] hat values at x [...]."""
    import torch
    k = torch.tensor(KNOTS, dtype=x.dtype, device=x.device)
    return (1.0 - (x.clamp(0.0, 1.0)[..., None] - k).abs() / HAT_HALF_WIDTH).clamp(min=0.0)


def starts_features_t(games: torch.Tensor, schedule: torch.Tensor, dtype=None) -> torch.Tensor:
    import torch
    dtype = torch.float64 if dtype is None else dtype
    g, s = games.to(dtype), schedule.to(dtype)
    return torch.cat([hats_t(g / s.clamp(min=1.0)), (games == schedule).to(dtype)[..., None]], dim=-1)


def minutes_features_t(games: torch.Tensor, starts: torch.Tensor, schedule: torch.Tensor, dtype=None) -> torch.Tensor:
    import torch
    dtype = torch.float64 if dtype is None else dtype
    g, j, s = games.to(dtype), starts.to(dtype), schedule.to(dtype)
    flags = torch.stack([(starts == 0), (starts == games), (games == schedule)], dim=-1).to(dtype)
    return torch.cat([hats_t(g / s.clamp(min=1.0)), hats_t(j / g.clamp(min=1.0)), flags], dim=-1)


def rate_shift_t(latent_minutes: torch.Tensor, games: torch.Tensor, coefficients: torch.Tensor,
                 regulation_minutes: float = 40.0) -> torch.Tensor:
    """Log-rate shifts [B, K, N_RATES] at latent minutes [B, K] for appearances [B] and coefficients [B, N_RATES, 4]."""
    import torch
    x = latent_minutes / (regulation_minutes * games.to(latent_minutes.dtype).clamp(min=1.0)[:, None])
    return bounded_t(torch.einsum("bkf,brf->bkr", hats_t(x), coefficients))


def bounded_t(s: torch.Tensor) -> torch.Tensor:
    import torch
    return SHIFT_BOUND * torch.tanh(s / SHIFT_BOUND)


def shifted_shapes_t(alpha: torch.Tensor, beta: torch.Tensor, mean_shift: torch.Tensor, concentration_shift: torch.Tensor,
                     floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The tensor form of ``shifted_shapes``. No short cut at zero shift, so gradients reach the coefficients there; at
    zero shift the result equals the inputs to rounding."""
    import torch
    q = torch.sigmoid(alpha.log() - beta.log() + mean_shift).clamp(*_Q_BOUNDS)
    kappa = (alpha + beta) * torch.exp(concentration_shift)
    return (q * kappa).clamp(min=floor), ((1.0 - q) * kappa).clamp(min=floor)


def conditional_shapes_t(c: dict, games: torch.Tensor, starts: torch.Tensor, schedule: torch.Tensor) -> dict:
    """Starts and minutes-share shapes at the observed appearances, starts and schedule (rows [B]); returns a new dict.
    Without the law's keys the dict is returned unchanged."""
    if "cond_starts" not in c:
        return c
    c = dict(c)
    fs = starts_features_t(games, schedule, c["alpha_j"].dtype)                       # [B, 5]
    cs = c["cond_starts"]                                                            # [B, 2, 5]
    c["alpha_j"], c["beta_j"] = shifted_shapes_t(c["alpha_j"], c["beta_j"], bounded_t((fs * cs[:, 0]).sum(-1)),
                                                 bounded_t((fs * cs[:, 1]).sum(-1)), STARTS_SHAPE_FLOOR)
    fm = minutes_features_t(games, starts, schedule, c["alpha_m"].dtype)              # [B, 11]
    cm = c["cond_minutes"]                                                           # [B, 2, 11]
    c["alpha_m"], c["beta_m"] = shifted_shapes_t(c["alpha_m"], c["beta_m"], bounded_t((fm * cm[:, 0]).sum(-1)),
                                                 bounded_t((fm * cm[:, 1]).sum(-1)), MINUTES_SHAPE_FLOOR)
    return c


def split_coefficients(raw: torch.Tensor) -> dict:
    """The [B, 72] output of the coefficient map as the three keys of SHAPES."""
    out, i = {}, 0
    for name, (a, b) in SHAPES.items():
        out[name] = raw[:, i:i + a * b].reshape(raw.shape[0], a, b)
        i += a * b
    return out
