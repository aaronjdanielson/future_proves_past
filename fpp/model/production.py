"""Normalized, ordered primitive-count distribution from paper eq:boxscore.

This initial executable submodel has constant rate/shape heads. It implements
the correct conditional sampling order, attempt/make constraints and foul
truncation; learned dependence of head parameters on preceding counts is a
subsequent neural-model phase. It never propagates conditional means as draws.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, isfinite, log, log1p
from types import MappingProxyType
from typing import Mapping

import numpy as np

from . import conditional_law as CL
from .distributions import (
    _count_parameter, _is_count, _positive,
    beta_binomial_log_prob, beta_binomial_sample,
    negative_binomial_log_prob, negative_binomial_sample,
    truncated_negative_binomial_log_prob, truncated_negative_binomial_sample,
)

COUNT_NAMES = ("A2", "K2", "A3", "K3", "Af", "Kf", "ORB", "DRB", "AST", "STL", "BLK", "TOV", "PF")
RATE_NAMES = ("A2", "A3", "Af", "ORB", "DRB", "AST", "STL", "BLK", "TOV", "PF")
MAKE_ATTEMPTS = {"K2": "A2", "K3": "A3", "Kf": "Af"}
# D-130: centring constants of the volume-aware makes law, ln(1 + reference attempts) per shot type. A centring only.
VOLUME_CENTER = {"K2": log1p(60.0), "K3": log1p(30.0), "Kf": log1p(30.0)}
# D-147: the linked season law lets each per-40 rate move with the season's minutes per game as a share of a regulation
# game: rate x (share / 0.4)^gamma. ln 0.4 is a centring only; gamma = 0 is the earlier law exactly; gamma > -1 keeps the
# expected count increasing in minutes.
RATE_SHARE_CENTER = log(0.4)
RATE_GAMMA_MIN = -0.9
assert len(RATE_NAMES) == CL.N_RATES, "conditional_law.N_RATES must match RATE_NAMES"


def rate_share_multiplier(gamma: float, latent_minutes: float, games: int, regulation_minutes: float = 40.0) -> float:
    """D-147: the factor on a per-40 rate at these latent minutes, (M*/(L·G) / 0.4)^gamma; 1 without the link."""
    if gamma == 0.0 or games <= 0 or latent_minutes <= 0:
        return 1.0
    return exp(gamma * (log(latent_minutes / (regulation_minutes * games)) - RATE_SHARE_CENTER))


def volume_shapes(alpha: float, beta: float, attempts: float, gamma: float, center: float) -> tuple[float, float]:
    """Beta-binomial shapes at the realized attempts under the volume-aware law (D-130): the mean moves on the logit scale
    by gamma * (ln(1 + attempts) - center); the concentration alpha + beta is unchanged. gamma = 0 returns the inputs."""
    if gamma == 0.0:
        return alpha, beta
    z = log(alpha) - log(beta) + gamma * (log1p(attempts) - center)
    q = min(max(1.0 / (1.0 + exp(-z)), 1e-9), 1.0 - 1e-9) if z > -700 else 1e-9
    kappa = alpha + beta
    return q * kappa, (1.0 - q) * kappa


def _rates() -> dict[str, float]:
    return dict(zip(RATE_NAMES, (9.0, 6.0, 4.0, 1.5, 4.0, 3.0, 1.0, 0.6, 2.0, 3.0)))


def _freeze_positive_mapping(values: Mapping[str, float], keys: tuple[str, ...], name: str) -> Mapping[str, float]:
    if set(values) != set(keys):
        raise ValueError(f"{name} must contain exactly {keys}")
    copied = {}
    for key in keys:
        value = float(values[key])
        _positive(value, f"{name}[{key}]")
        copied[key] = value
    return MappingProxyType(copied)


@dataclass(frozen=True)
class ProductionParameters:
    """Rates per regulation game and NB dispersions; BB shapes for makes."""
    rates: Mapping[str, float] = field(default_factory=_rates)
    dispersions: Mapping[str, float] = field(default_factory=lambda: {key: 15.0 for key in RATE_NAMES})
    makes_alpha: Mapping[str, float] = field(default_factory=lambda: {"K2": 10.0, "K3": 7.0, "Kf": 15.0})
    makes_beta: Mapping[str, float] = field(default_factory=lambda: {"K2": 10.0, "K3": 13.0, "Kf": 5.0})
    foul_limit_per_game: int = 5
    # D-130: volume-aware makes law. gamma = 0 (the default) is the law without it, exactly.
    makes_gamma: Mapping[str, float] = field(default_factory=lambda: dict.fromkeys(MAKE_ATTEMPTS, 0.0))
    makes_center: Mapping[str, float] = field(default_factory=lambda: dict(VOLUME_CENTER))
    # D-147: the linked season law's rate exponents on minutes per game, one per rate (zero = the earlier law exactly)
    rate_gamma: Mapping[str, float] = field(default_factory=lambda: dict.fromkeys(RATE_NAMES, 0.0))
    # D-147 amendment: the conditional season law's coefficients on h(minutes per game), one row of CL.RATE_FEATURES per
    # rate; None (the default) is the earlier law exactly
    rates_conditional: Mapping[str, tuple] | None = None

    def __post_init__(self) -> None:
        for name, keys in (("rates", RATE_NAMES), ("dispersions", RATE_NAMES), ("makes_alpha", tuple(MAKE_ATTEMPTS)), ("makes_beta", tuple(MAKE_ATTEMPTS))):
            object.__setattr__(self, name, _freeze_positive_mapping(getattr(self, name), keys, name))
        _count_parameter(self.foul_limit_per_game, "foul_limit_per_game")
        if self.foul_limit_per_game == 0:
            raise ValueError("foul_limit_per_game must be positive")
        for name in ("makes_gamma", "makes_center"):
            values = getattr(self, name)
            if set(values) != set(MAKE_ATTEMPTS) or any(not isfinite(float(values[k])) for k in MAKE_ATTEMPTS):
                raise ValueError(f"{name} must contain a finite value for exactly {tuple(MAKE_ATTEMPTS)}")
            object.__setattr__(self, name, MappingProxyType({k: float(values[k]) for k in MAKE_ATTEMPTS}))
        values = self.rate_gamma
        if set(values) != set(RATE_NAMES) or any(not isfinite(float(values[k])) or float(values[k]) < RATE_GAMMA_MIN for k in RATE_NAMES):
            raise ValueError(f"rate_gamma must contain a finite value >= {RATE_GAMMA_MIN} for exactly {RATE_NAMES}")
        object.__setattr__(self, "rate_gamma", MappingProxyType({k: float(values[k]) for k in RATE_NAMES}))
        if self.rates_conditional is not None:
            values = self.rates_conditional
            if set(values) != set(RATE_NAMES):
                raise ValueError(f"rates_conditional must contain exactly {RATE_NAMES}")
            table = CL.check_coefficients([values[k] for k in RATE_NAMES], CL.SHAPES["cond_rates"], "rates_conditional")
            object.__setattr__(self, "rates_conditional", MappingProxyType(dict(zip(RATE_NAMES, table))))
            if any(v != 0.0 for v in self.rate_gamma.values()):
                raise ValueError("the linked (D-147 09:30) and conditional season laws are exclusive")

    def rate_at(self, name: str, latent_minutes: float, games: int, regulation_minutes: float = 40.0) -> float:
        """The per-40 rate of ``name`` at these latent minutes: the heads' rate, moved by the linked law or the
        conditional law (D-147 amendment) when one is on."""
        rate = self.rates[name] * rate_share_multiplier(self.rate_gamma[name], latent_minutes, games, regulation_minutes)
        if self.rates_conditional is None:
            return rate
        s = CL.shift(self.rates_conditional[name], CL.rate_features(latent_minutes, games, regulation_minutes))
        return rate if s == 0.0 else rate * exp(s)

    def makes_shapes(self, name: str, attempts: float) -> tuple[float, float]:
        """(alpha, beta) of makes given this many attempts."""
        return volume_shapes(self.makes_alpha[name], self.makes_beta[name], attempts, self.makes_gamma[name], self.makes_center[name])


def valid_counts(counts: Mapping[str, int], games: int, params: ProductionParameters) -> bool:
    if not isinstance(counts, Mapping) or set(counts) != set(COUNT_NAMES):
        return False
    if not _is_count(games) or any(not _is_count(counts[key]) for key in COUNT_NAMES):
        return False
    if any(counts[make] > counts[attempt] for make, attempt in MAKE_ATTEMPTS.items()):
        return False
    if counts["PF"] > params.foul_limit_per_game * games:
        return False
    return games > 0 or all(counts[key] == 0 for key in COUNT_NAMES)


def log_prob(
    counts: Mapping[str, int], latent_minutes: float, games: int,
    params: ProductionParameters, regulation_minutes: float = 40.0,
) -> float:
    """Return the joint discrete count log PMF, or -inf off support."""
    _positive(regulation_minutes, "regulation_minutes")
    if (
        not valid_counts(counts, games, params)
        or not isinstance(latent_minutes, (int, float, np.integer, np.floating))
        or not isfinite(latent_minutes)
        or latent_minutes < 0
    ):
        return -np.inf
    if games == 0:
        return 0.0 if latent_minutes == 0 else -np.inf
    exposure = latent_minutes / regulation_minutes
    result = 0.0
    for name in COUNT_NAMES:
        if name in MAKE_ATTEMPTS:
            result += beta_binomial_log_prob(counts[name], counts[MAKE_ATTEMPTS[name]], *params.makes_shapes(name, counts[MAKE_ATTEMPTS[name]]))
        elif name == "PF":
            rate = params.rate_at(name, latent_minutes, games, regulation_minutes)
            result += truncated_negative_binomial_log_prob(counts[name], exposure * rate, params.dispersions[name], params.foul_limit_per_game * games)
        else:
            rate = params.rate_at(name, latent_minutes, games, regulation_minutes)
            result += negative_binomial_log_prob(counts[name], exposure * rate, params.dispersions[name])
    return float(result)


def sample(
    latent_minutes: float, games: int, params: ProductionParameters,
    rng: np.random.Generator, regulation_minutes: float = 40.0,
) -> dict[str, int]:
    games = _count_parameter(games, "games")
    _positive(regulation_minutes, "regulation_minutes")
    if not isfinite(latent_minutes) or latent_minutes < 0:
        raise ValueError("latent_minutes must be finite and nonnegative")
    if games == 0:
        if latent_minutes != 0:
            raise ValueError("zero games requires zero latent minutes")
        return dict.fromkeys(COUNT_NAMES, 0)
    exposure = latent_minutes / regulation_minutes
    counts = {}
    for name in COUNT_NAMES:
        if name in MAKE_ATTEMPTS:
            counts[name] = beta_binomial_sample(counts[MAKE_ATTEMPTS[name]], *params.makes_shapes(name, counts[MAKE_ATTEMPTS[name]]), rng)
        elif name == "PF":
            rate = params.rate_at(name, latent_minutes, games, regulation_minutes)
            counts[name] = truncated_negative_binomial_sample(exposure * rate, params.dispersions[name], params.foul_limit_per_game * games, rng)
        else:
            rate = params.rate_at(name, latent_minutes, games, regulation_minutes)
            counts[name] = negative_binomial_sample(exposure * rate, params.dispersions[name], rng)
    return counts


def derived_totals(counts: Mapping[str, int]) -> dict[str, int]:
    """Deterministic identities; these are not additional likelihood factors."""
    if set(counts) != set(COUNT_NAMES) or any(not _is_count(counts[key]) for key in COUNT_NAMES):
        raise ValueError("counts must contain exactly the 13 nonnegative integer primitives")
    if any(counts[make] > counts[attempt] for make, attempt in MAKE_ATTEMPTS.items()):
        raise ValueError("makes exceed attempts")
    return {
        "points": int(2 * counts["K2"] + 3 * counts["K3"] + counts["Kf"]),
        "rebounds": int(counts["ORB"] + counts["DRB"]),
        "field_goals_made": int(counts["K2"] + counts["K3"]),
        "field_goals_attempted": int(counts["A2"] + counts["A3"]),
    }


def points(counts: Mapping[str, int]) -> int:
    """Exact points identity from the 13 primitive count fields."""
    return derived_totals(counts)["points"]
