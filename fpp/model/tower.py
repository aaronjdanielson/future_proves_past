"""The reference game tower (paper §3.2–3.4, App. C.1) and its outcome heads.

Games share one 64→32 encoder over transformed fields, field masks, clocks,
and 8-dimensional category embeddings. A channel is summarized without
learned attention: an exposure-weighted mean $h^L$ (weights $n_g+1$), a
recency-weighted mean $h^R$ (half-life 0.5 years), their difference, a
projected within-/between-season contrast, the evidence features, and
presence flags, fused by a 64→32 MLP with LayerNorm. An empty channel
returns a learned vector and zero evidence. The international channel and
the prior-NCAA channel use the same encoder and separate fusions. The
translator (64→32) maps both channel vectors, the static inputs
$Z_{it}, C_{jt}^{(c_t)}$, and the time basis $v_{\\rm time}$ to $u$; the
heads map $u$ to the season-distribution parameters with logistic links
for probabilities and softplus links for positive parameters, initialized
at the intercept-only reference so an untrained tower reproduces it.

Capacity and direction options (D-070): ``width`` (the representation size
D, registered 32) and ``hidden`` (the MLP hidden size, registered 64) are
constructor arguments; ``direction_film`` adds a learned feature-wise
scale and shift on the fused channel vectors conditioned on the example's
direction (forward or reconstruction), initialized at the identity; and
``future_head`` adds a linear head on $u$ predicting a player's later
professional production (the "future" auxiliary target). The defaults
reproduce the registered architecture exactly.

Low-hanging-fruit options (D-074): ``attention_pool`` adds a learned,
masked softmax attention mean over the game encodings to each channel's
fusion input (scores zero-initialized, so attention starts uniform), and
``head_hidden`` puts a GELU hidden layer before the parameter map of the
outcome heads (0 = the registered linear heads).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as Fn

from .distributions import SeasonParameters
from . import conditional_law as CL
from .production import MAKE_ATTEMPTS, RATE_GAMMA_MIN, RATE_NAMES, VOLUME_CENTER
from . import features as F

D = 32
HIDDEN = 64
EMBED = 8
DTYPE64 = torch.float64
EB_PRIOR_MEANS = [0.50, 0.33, 0.70]   # D-141: initial prior make probabilities, 2P, 3P, FT
EB_PRIOR_STRENGTH = 10.0              # D-141: initial prior strength in attempts (Daly-Grafstein & Bornn's tuned value)


def _inv_softplus(y: float) -> float:
    return float(math.log(math.expm1(y)))


def _mlp(inp: int, out: int = D, hidden: int = HIDDEN) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, out), nn.LayerNorm(out))


class GameEncoder(nn.Module):
    def __init__(self, n_fields: int, vocab_sizes: list[int], n_clocks: int = len(F.CLOCK_NAMES), width: int = D, hidden: int = HIDDEN):
        super().__init__()
        self.width = width
        self.embeddings = nn.ModuleList([nn.Embedding(n + 1, EMBED) for n in vocab_sizes])
        self.net = _mlp(2 * n_fields + n_clocks + EMBED * len(vocab_sizes), width, hidden)

    def forward(self, ch: dict) -> torch.Tensor:
        parts = [ch["x"], ch["mask"].float(), ch["clocks"]]
        parts += [emb(ch["cats"][..., j]) for j, emb in enumerate(self.embeddings)]
        return self.net(torch.cat(parts, dim=-1))          # [B, T, D]


def masked_mean(e: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted mean over T with weights already zero on invalid games; zero vector when no weight."""
    total = w.sum(dim=1, keepdim=True)
    return (e * w.unsqueeze(-1)).sum(dim=1) / total.clamp(min=1e-12)


class SummaryEncoder(nn.Module):
    """D-139 (paper sec:summary, eq:summary): encodes each season-summary record (standardized totals and rates, exposure,
    years before the target, level) and returns the exposure-weighted mean and a presence flag per example. Records are
    separate inputs, never pseudo-games; a period enters here only when no game logs cover it."""

    def __init__(self, n_fields: int = len(F.SUMMARY_FIELDS), width: int = D, hidden: int = HIDDEN, n_levels: int = len(F.SUMMARY_LEVEL_CODES)):
        super().__init__()
        self.level = nn.Embedding(n_levels + 1, EMBED)
        self.net = _mlp(2 * n_fields + EMBED, width, hidden)

    def forward(self, sb: dict) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([sb["x"], sb["mask"].float(), self.level(sb["level"])], dim=-1))      # [B, S, D]
        w = sb["weight"] * sb["valid"]
        return masked_mean(h, w), sb["present"]


class ChannelPool(nn.Module):
    """Fixed-weight summaries, contrasts, evidence, and fusion for one channel."""

    def __init__(self, half_life_years: float = F.HALF_LIFE_YEARS, width: int = D, hidden: int = HIDDEN, attention: bool = False,
                 eb_shooting: bool = False):
        super().__init__()
        self.half_life = half_life_years
        self.width = width
        self.season_projection = nn.Linear(2 * width + 2, width)
        n_in = 4 * width + width + 1 + len(F.EVIDENCE_NAMES) + 3   # hL, hR, dRL, dseason, z_sum, flag, evidence, m_hist
        # D-141 (after Daly-Grafstein & Bornn 2019): an empirical-Bayes summary of the channel's shooting from its sufficient
        # statistics (total makes and attempts per shot type), shrunk toward a learned prior mean with a learned strength in
        # attempts; nine inputs join the fusion. Off by default, so earlier runs load unchanged.
        self.eb_shooting = bool(eb_shooting)
        if self.eb_shooting:
            n_in += 3 * len(EB_PRIOR_MEANS)
            self.eb_mean_logit = nn.Parameter(torch.logit(torch.tensor(EB_PRIOR_MEANS)))
            self.eb_strength_raw = nn.Parameter(torch.full((len(EB_PRIOR_MEANS),), _inv_softplus(EB_PRIOR_STRENGTH - 1.0)))
        # D-074: a learned attention mean h_A over the game encodings joins the fusion input; zero-initialized scores
        # make the attention uniform at the start, so training decides which games count.
        self.score = nn.Linear(width, 1) if attention else None
        if self.score is not None:
            nn.init.zeros_(self.score.weight)
            nn.init.zeros_(self.score.bias)
            n_in += width
        self.fusion = _mlp(n_in, width, hidden)
        self.empty = nn.Parameter(torch.zeros(width))

    def forward(self, e: torch.Tensor, ch: dict, summary: tuple | None = None) -> torch.Tensor:
        """``summary`` (D-139): (z_sum [B, D], present [B]) from the summary encoder, filling the slot the fusion always had."""
        valid = ch["valid"]                                           # [B, T]
        w = ch["weight"] * valid
        h_l = masked_mean(e, w)
        w_r = w * torch.pow(2.0, -ch["recency"] / self.half_life)
        h_r = masked_mean(e, w_r)
        d_rl = h_r - h_l
        d_season, flags = self.contrasts(e, ch, w)
        B = e.shape[0]
        if summary is None:
            z_sum = torch.zeros(B, self.width, device=e.device)        # no summary channel (every run before D-139)
            z_flag = torch.zeros(B, 1, device=e.device)
            present = ch["present"].float().unsqueeze(-1)
        else:
            has = summary[1].to(e.device)
            z_sum = torch.where(has.unsqueeze(-1), summary[0], torch.zeros_like(summary[0]))
            z_flag = has.float().unsqueeze(-1)
            present = (ch["present"] | has).float().unsqueeze(-1)     # a player known only from summaries is present
        m_hist = torch.cat([present, flags], dim=-1)
        parts = [h_l, h_r, d_rl, d_season, z_sum, z_flag, ch["evidence"], m_hist]
        if self.eb_shooting:
            parts.append(self.eb_features(ch) * present)
        if self.score is not None:
            scores = self.score(e).squeeze(-1).masked_fill(~valid, -1e9)   # [B, T]; invalid rows get no weight
            attn = torch.softmax(scores, dim=1) * valid.float()
            parts.insert(3, (e * attn.unsqueeze(-1)).sum(dim=1))          # h_A
        fused = self.fusion(torch.cat(parts, dim=-1))
        return torch.where(present.bool(), fused, self.empty.expand(B, self.width))

    def eb_prior(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(prior mean, prior strength in attempts) per shot type: 2P, 3P, FT."""
        return torch.sigmoid(self.eb_mean_logit), Fn.softplus(self.eb_strength_raw) + 1.0

    def eb_features(self, ch: dict) -> torch.Tensor:
        """D-141: totals over the valid games with known counts, posterior mean (K + κμ)/(A + κ) and its SD, as
        [10(p̂ − μ), 10·SD, log(1 + A)/3] per shot type ([B, 9])."""
        S = len(EB_PRIOR_MEANS)
        if "shots" not in ch:                                         # batches built without shot counts (pool batches)
            return torch.zeros(ch["valid"].shape[0], 3 * S, device=ch["valid"].device)
        known = (ch["shots_known"] & ch["valid"].unsqueeze(-1)).float()
        shots = ch["shots"]
        attempts = (shots[..., 0::2] * known).sum(dim=1)              # [B, S]
        makes = torch.minimum((shots[..., 1::2] * known).sum(dim=1), attempts)
        mu, kappa = self.eb_prior()
        p = (makes + kappa * mu) / (attempts + kappa)
        sd = torch.sqrt(p * (1.0 - p) / (attempts + kappa + 1.0))
        return torch.cat([10.0 * (p - mu), 10.0 * sd, torch.log1p(attempts) / 3.0], dim=-1)

    def contrasts(self, e, ch, w):
        valid, season, order = ch["valid"], ch["season"], ch["order"]
        neg = torch.full_like(season, -1)
        latest = torch.where(valid, season, neg).max(dim=1).values          # [B]
        in_latest = valid & (season == latest.unsqueeze(1))
        # Rank from the end among latest-season games by stored chronological order, not tensor position,
        # so a permuted batch of complete records gives the same contrast.
        later = in_latest.unsqueeze(1) & (order.unsqueeze(1) > order.unsqueeze(2))   # [B, i, j]: j later than i
        r = 1 + later.sum(dim=2)                                                     # 1 = latest game
        n_latest = in_latest.sum(dim=1)
        last5 = in_latest & (r <= 5)
        prev5 = in_latest & (r > 5) & (r <= 10)
        has_within = (n_latest >= 10).float().unsqueeze(-1)
        within = (masked_mean(e, last5.float()) - masked_mean(e, prev5.float())) * has_within
        prev_season = torch.where(valid & (season < latest.unsqueeze(1)), season, neg).max(dim=1).values
        in_prev = valid & (season == prev_season.unsqueeze(1))
        has_between = ((prev_season >= 0) & (n_latest > 0)).float().unsqueeze(-1)
        between = (masked_mean(e, w * in_latest) - masked_mean(e, w * in_prev)) * has_between
        flags = torch.cat([has_within, has_between], dim=-1)
        return self.season_projection(torch.cat([within, between, flags], dim=-1)), flags


class Translator(nn.Module):
    def __init__(self, static_vocab_sizes: list[int], n_static: int | None = None, width: int = D, hidden: int = HIDDEN,
                 direction_film: bool = False):
        super().__init__()
        self.width = width
        self.embeddings = nn.ModuleList([nn.Embedding(n + 1, EMBED) for n in static_vocab_sizes])
        self.n_static_continuous = len(F.STATIC_CONTINUOUS) if n_static is None else int(n_static)   # schema width (D-065)
        n_static = 2 * self.n_static_continuous + EMBED * len(static_vocab_sizes)
        n_time = 2 * (3 + 2 * len(F.TIME_BASIS_CENTERS))
        self.net = _mlp(2 * width + n_static + n_time, width, hidden)
        # D-070: feature-wise scale and shift of the two fused channel vectors by direction (0 forward, 1 reconstruction),
        # zero-initialized so the registered mapping is reproduced until trained.
        self.film = nn.Embedding(2, 4 * width) if direction_film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)

    def forward(self, h_intl, h_ncaa, batch) -> torch.Tensor:
        channels = torch.cat([h_intl, h_ncaa], dim=-1)
        if self.film is not None:
            if "direction" not in batch:                                # pool batches carry no direction (review 2026-11-27)
                raise ValueError("direction FiLM needs each example's direction; pretraining-pool batches have none "
                                 "(direction_film cannot be combined with the pool arms B, C, C_shuf)")
            idx = (batch["direction"] > 0).long()                       # +1 reconstruction, -1 forward (features.collate)
            gamma, beta = self.film(idx).chunk(2, dim=-1)
            channels = channels * (1.0 + gamma) + beta
        parts = [channels, batch["static"], batch["static_mask"].float()]
        parts += [emb(batch["static_cats"][:, j]) for j, emb in enumerate(self.embeddings)]
        parts += [batch["time"], batch["time_mask"].float()]
        return self.net(torch.cat(parts, dim=-1))


def _inverse_softplus(v: float) -> float:
    return math.log(math.expm1(v)) if v < 20 else v


# Registered parameter domain (D-026). Positive parameters are floor + softplus(raw); the floors keep
# every head inside the region where the fixed-node quadrature meets its tolerance (tested against
# the SciPy reference on a shape grid down to these values) and away from degenerate shapes.
PARAMETER_FLOORS = {"alpha_g": 0.05, "beta_g": 0.05, "alpha_j": 0.05, "beta_j": 0.05, "nu": 1e-4,
                    "alpha_m": 0.25, "beta_m": 0.25, "rates": 1e-3, "dispersions": 0.1,
                    "makes_alpha": 0.1, "makes_beta": 0.1}
PROBABILITY_BOUNDS = (1e-4, 1 - 1e-4)


def _inverse_softplus_above(value: float, floor: float) -> float:
    return _inverse_softplus(max(value - floor, 1e-6))


def _logit_within(p: float) -> float:
    """Raw value whose bounded logistic link returns p exactly."""
    lo, hi = PROBABILITY_BOUNDS
    q = min(max((p - lo) / (hi - lo), 1e-9), 1 - 1e-9)
    return _logit(q)


class OutcomeHeads(nn.Module):
    """u → season-distribution parameters, initialized at the reference values.

    This reference family conditions every head on the player representation
    only; the paper also allows dependence on preceding outcomes (games,
    earlier counts), which is a later head extension.
    """
    ORDER = ["pi_g", "alpha_g", "beta_g", "alpha_j", "beta_j", "nu", "alpha_m", "beta_m", "pi_m"]

    def __init__(self, reference: SeasonParameters | None = None, init_scale: float = 0.05, width: int = D, head_hidden: int = 0,
                 volume_law: bool = False, linked_law: bool = False, conditional_law: bool = False):
        super().__init__()
        if linked_law and conditional_law:
            raise ValueError("the linked (D-147 09:30) and conditional season laws are exclusive")
        p = reference or SeasonParameters()
        # D-130: the volume-aware makes law — one learned scalar per shot type, shared by all players, starting at 0 (the
        # law without it); the centring constants are fixed. Absent (None) unless requested, so earlier runs load unchanged.
        self.makes_gamma = nn.Parameter(torch.zeros(len(MAKE_ATTEMPTS))) if volume_law else None
        # D-147: the linked season law — two minutes links (appearances, starts) and one rate exponent per rate on minutes
        # per game, shared by all players, starting at 0 (the law without links). Absent unless requested.
        self.minutes_link = nn.Parameter(torch.zeros(2)) if linked_law else None
        self.rate_gamma = nn.Parameter(torch.zeros(len(RATE_NAMES))) if linked_law else None
        self.register_buffer("makes_center", torch.tensor([VOLUME_CENTER[n] for n in MAKE_ATTEMPTS], dtype=DTYPE64), persistent=False)
        prod = p.production
        fl = PARAMETER_FLOORS
        self.n_out = 9 + 2 * len(RATE_NAMES) + 2 * len(MAKE_ATTEMPTS)
        # D-074: an optional GELU hidden layer before the parameter map (0 = the registered linear heads); the map's
        # weights are scaled down at init either way, so the heads start at the reference intercepts.
        self.pre = nn.Sequential(nn.Linear(width, head_hidden), nn.GELU()) if head_hidden > 0 else None
        self.linear = nn.Linear(head_hidden if head_hidden > 0 else width, self.n_out)
        # D-147 amendment: the conditional season law's per-player coefficients, c(u) = W u + b, from the same input as the
        # parameter map. W and b start at zero, so the law starts as the reference law. Absent unless requested.
        self.cond = None
        if conditional_law:
            self.cond = nn.Linear(head_hidden if head_hidden > 0 else width, CL.N_COEFFICIENTS)
            nn.init.zeros_(self.cond.weight)
            nn.init.zeros_(self.cond.bias)
        with torch.no_grad():
            self.linear.weight.mul_(init_scale)
            bias = [_logit_within(p.participation_probability), _inverse_softplus_above(p.games_alpha, fl["alpha_g"]),
                    _inverse_softplus_above(p.games_beta, fl["beta_g"]), _inverse_softplus_above(p.starts_alpha, fl["alpha_j"]),
                    _inverse_softplus_above(p.starts_beta, fl["beta_j"]), _inverse_softplus_above(p.overtime_rate_per_game, fl["nu"]),
                    _inverse_softplus_above(p.minutes_alpha, fl["alpha_m"]), _inverse_softplus_above(p.minutes_beta, fl["beta_m"]),
                    _logit_within(p.minutes_max_probability)]
            bias += [_inverse_softplus_above(prod.rates[n], fl["rates"]) for n in RATE_NAMES]
            bias += [_inverse_softplus_above(prod.dispersions[n], fl["dispersions"]) for n in RATE_NAMES]
            bias += [_inverse_softplus_above(prod.makes_alpha[n], fl["makes_alpha"]) for n in MAKE_ATTEMPTS]
            bias += [_inverse_softplus_above(prod.makes_beta[n], fl["makes_beta"]) for n in MAKE_ATTEMPTS]
            self.linear.bias.copy_(torch.tensor(bias, dtype=self.linear.bias.dtype))
        self.regulation_minutes = float(p.regulation_minutes)
        self.overtime_minutes = float(p.overtime_minutes)
        self.foul_limit_per_game = int(prod.foul_limit_per_game)

    def forward(self, u: torch.Tensor) -> dict:
        h = u if self.pre is None else self.pre(u)
        raw = self.linear(h).to(DTYPE64)
        k, r, m = 9, len(RATE_NAMES), len(MAKE_ATTEMPTS)
        fl = PARAMETER_FLOORS
        lo, hi = PROBABILITY_BOUNDS

        def prob(x):
            return lo + (hi - lo) * torch.sigmoid(x)

        def pos(x, name):
            return fl[name] + Fn.softplus(x)

        out = {"pi_g": prob(raw[:, 0]), "alpha_g": pos(raw[:, 1], "alpha_g"), "beta_g": pos(raw[:, 2], "beta_g"),
               "alpha_j": pos(raw[:, 3], "alpha_j"), "beta_j": pos(raw[:, 4], "beta_j"), "nu": pos(raw[:, 5], "nu"),
               "alpha_m": pos(raw[:, 6], "alpha_m"), "beta_m": pos(raw[:, 7], "beta_m"), "pi_m": prob(raw[:, 8]),
               "rates": pos(raw[:, k:k + r], "rates"), "dispersions": pos(raw[:, k + r:k + 2 * r], "dispersions"),
               "makes_alpha": pos(raw[:, k + 2 * r:k + 2 * r + m], "makes_alpha"),
               "makes_beta": pos(raw[:, k + 2 * r + m:], "makes_beta")}
        if self.makes_gamma is not None:
            out["makes_gamma"] = self.makes_gamma.to(DTYPE64).expand(raw.shape[0], -1)
            out["makes_center"] = self.makes_center.to(raw.device).expand(raw.shape[0], -1)
        if self.minutes_link is not None:                                   # D-147
            out["minutes_link"] = self.minutes_link.to(DTYPE64).expand(raw.shape[0], -1)
            out["rate_gamma"] = self.rate_gamma.to(DTYPE64).clamp(min=RATE_GAMMA_MIN).expand(raw.shape[0], -1)
        if self.cond is not None:                                           # D-147 amendment
            out.update(CL.split_coefficients(self.cond(h).to(DTYPE64)))
        return out


def _logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


class PretrainHead(nn.Module):
    """Next-game head for the pool objective (D-032): the shared representation plus the next
    game's context (its competition and venue, and the strengths available at the prediction
    date) → per-game season-distribution parameters through its own OutcomeHeads, so the
    forward heads never see pool targets."""

    def __init__(self, encoder: GameEncoder, n_context: int, reference: SeasonParameters | None = None, width: int = D, hidden: int = HIDDEN):
        super().__init__()
        self.encoder_embeddings = encoder.embeddings          # shared category embeddings
        self.net = _mlp(width + 2 * n_context + EMBED * len(encoder.embeddings), width, hidden)
        self.heads = OutcomeHeads(reference, width=width)

    def forward(self, u: torch.Tensor, batch: dict) -> dict:
        parts = [u, batch["context"], batch["context_mask"].float()]
        parts += [emb(batch["context_cats"][:, j]) for j, emb in enumerate(self.encoder_embeddings)]
        return self.heads(self.net(torch.cat(parts, dim=-1)))


ARCHITECTURE_DEFAULTS = {"width": D, "hidden": HIDDEN, "direction_film": False, "future_head": False,
                         "head_hidden": 0, "attention_pool": False, "static_branch": False, "volume_law": False,
                         "summary_channel": False, "eb_shooting": False}


class EvidenceGate(nn.Module):
    """D-097: blend weight g in (0, 1) on the history-based representation, from how much tracked evidence there is:
    channel presence and log game counts. Zero-initialised weights with bias 0 (g = 1/2 everywhere at the start); a
    player without any history gets the same learned g, so the blend for that cohort is one learned constant."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, batch: dict) -> torch.Tensor:
        ev = torch.stack([batch["intl"]["present"].float(), batch["ncaa"]["present"].float(),
                          batch["intl"]["evidence"][:, 0], batch["ncaa"]["evidence"][:, 0]], dim=-1)
        return torch.sigmoid(self.linear(ev))
# The constructor arguments a recorded architecture may carry. D-147's "linked_law" is recorded only when on, so it is a key
# here but not a default: the manifests of runs without it are unchanged.
ARCHITECTURE_KEYS = tuple(ARCHITECTURE_DEFAULTS) + ("linked_law", "conditional_law")   # the D-147 amendment's key likewise


class ReferenceTower(nn.Module):
    """Encoder → per-channel pooling/fusion → translator → heads (+ the pool's next-game head)."""

    def __init__(self, vocab_sizes: list[int], static_vocab_sizes: list[int], reference: SeasonParameters | None = None,
                 n_context: int = 0, n_fields: int | None = None, n_static: int | None = None,
                 width: int = D, hidden: int = HIDDEN, direction_film: bool = False, future_head: bool = False,
                 head_hidden: int = 0, attention_pool: bool = False, static_branch: bool = False, volume_law: bool = False,
                 summary_channel: bool = False, eb_shooting: bool = False, linked_law: bool = False, conditional_law: bool = False):
        super().__init__()
        self.architecture = {"width": int(width), "hidden": int(hidden), "direction_film": bool(direction_film), "future_head": bool(future_head),
                             "head_hidden": int(head_hidden), "attention_pool": bool(attention_pool), "static_branch": bool(static_branch),
                             "volume_law": bool(volume_law), "summary_channel": bool(summary_channel), "eb_shooting": bool(eb_shooting)}
        if linked_law:              # D-147; recorded only when on, so the manifests of runs without it are unchanged
            self.architecture["linked_law"] = True
        if conditional_law:         # D-147 amendment; likewise recorded only when on
            self.architecture["conditional_law"] = True
        # D-139: one summary encoder shared by the two channels; absent unless requested, so earlier runs load unchanged
        self.summary_encoder = SummaryEncoder(width=width, hidden=hidden) if summary_channel else None
        # Input widths follow the run's feature schema (D-065); the defaults are the registered v7 widths.
        self.encoder = GameEncoder(len(F.FIELD_NAMES) if n_fields is None else int(n_fields), vocab_sizes, width=width, hidden=hidden)
        self.pool_intl = ChannelPool(width=width, hidden=hidden, attention=attention_pool, eb_shooting=eb_shooting)
        self.pool_ncaa = ChannelPool(width=width, hidden=hidden, attention=attention_pool, eb_shooting=eb_shooting)
        self.translator = Translator(static_vocab_sizes, n_static, width=width, hidden=hidden, direction_film=direction_film)
        self.heads = OutcomeHeads(reference, width=width, head_hidden=head_hidden, volume_law=volume_law, linked_law=linked_law,
                                  conditional_law=conditional_law)
        self.pretrain_head = PretrainHead(self.encoder, n_context, reference, width=width, hidden=hidden) if n_context else None
        self.future_head = nn.Linear(width, 1) if future_head else None
        # D-097: a static-only branch (the same static, category and time inputs, no game channels) that only forward
        # examples train, blended with the history-based representation by an evidence gate. With little evidence the
        # prediction leans on a mapping that reconstruction cannot pull toward players with long later careers.
        self.static_branch = Translator(static_vocab_sizes, n_static, width=width, hidden=hidden) if static_branch else None
        self.gate = EvidenceGate() if static_branch else None

    def reset_heads(self, reference: SeasonParameters | None = None) -> None:
        """Fresh outcome heads at ``reference``, with this tower's recorded head architecture (width, head_hidden), so a
        pretrained tower's forward heads match what its manifest says (D-095)."""
        self.heads = OutcomeHeads(reference, width=self.architecture["width"], head_hidden=self.architecture["head_hidden"],
                                  volume_law=self.architecture.get("volume_law", False), linked_law=self.architecture.get("linked_law", False),
                                  conditional_law=self.architecture.get("conditional_law", False))

    def represent(self, batch: dict) -> torch.Tensor:
        s_intl = s_ncaa = None
        if self.summary_encoder is not None and "intl_sum" in batch:                     # pool batches carry no summaries
            s_intl, s_ncaa = self.summary_encoder(batch["intl_sum"]), self.summary_encoder(batch["ncaa_sum"])
        h_intl = self.pool_intl(self.encoder(batch["intl"]), batch["intl"], s_intl)
        h_ncaa = self.pool_ncaa(self.encoder(batch["ncaa"]), batch["ncaa"], s_ncaa)
        u = self.translator(h_intl, h_ncaa, batch)
        if self.static_branch is None:
            return u
        zeros = torch.zeros_like(h_intl)
        u_static = self.static_branch(zeros, zeros, batch)
        direction = batch.get("direction")                                # pool batches carry none: not forward
        forward = (direction < 0).unsqueeze(-1) if direction is not None else torch.zeros_like(u[:, :1], dtype=torch.bool)
        u_static = torch.where(forward, u_static, u_static.detach())     # trained by forward examples only
        g = self.gate(batch)
        return g * u + (1.0 - g) * u_static

    def forward(self, batch: dict) -> dict:
        u = self.represent(batch)
        out = self.heads(u)
        if self.future_head is not None:
            out["future"] = self.future_head(u).squeeze(-1)        # standardized later-career production (D-070)
        return out

    def pretrain_forward(self, batch: dict) -> dict:
        """Pool objective: the same encoder, pooling, and translator (NCAA channel empty, static and
        time inputs hidden by their masks), then the next-game head."""
        if self.pretrain_head is None:
            raise ValueError("The tower was built without a pretraining head")
        return self.pretrain_head(self.represent(batch), batch)
