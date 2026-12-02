"""Train and score one arm on one rolling fold (milestone 0.3).

Fold $v$: units of seasons $\\le v-2$ train, units of season $v-1$ decide
early stopping (forward NLL, never the scored season), units of season $v$
are scored once with the selected epoch. Arms available here:

* ``A`` — forward supervision only;
* ``D`` — forward plus reconstruction windows of training units (seasons
  $\\le v-2$, so no early-stopping label is reconstructed), weighted per
  direction by the paper's player-balanced rule or, under
  ``weighting="season_balanced"`` with a ``first_year_share`` (D-062), by
  unit with first seasons carrying that share; the early-stopping score is
  then the same first-season-weighted mean over the stopping season.

Pretraining-pool arms (B, C, C_shuf) need the pool objective and come with
milestone 0.4. The intercept-only model fitted by L-BFGS on the training
units is scored alongside as the baseline every arm must beat.
"""
from __future__ import annotations

import dataclasses
import gc

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.folds import Fold, player_index
from ..data.manifests import file_sha256, load_manifest, write_manifest
from ..data.tables import read_tables
from ..model import features as F
from ..model.dataset import FOLD_SAFE_PREPROCESSING, FoldDataset, cohort_masks, first_year_flags, future_targets, stratum_weights
from ..model.distributions import SeasonParameters
from ..model.baseline import AggregateBaseline
from ..model.observation import SummedRoundingSensitivityKernel
from ..model.torch_likelihood import DifferentiableSeasonLikelihood, InterceptOnlySeasonModel, SeasonBatch
from ..model.tower import ARCHITECTURE_DEFAULTS, PARAMETER_FLOORS, ReferenceTower
from .recovery import fit as lbfgs_fit

STRATA = ["intl_entrant", "first_year", "later_year_intl", "no_tracked_history", "club_50plus"]


def season_batch(batch: dict) -> SeasonBatch:
    return SeasonBatch(batch["games"], batch["starts"], batch["minutes"], batch["counts"], batch["schedule"],
                       batch["overtime"].long(), batch["overtime_known"])


def _subset(ds: FoldDataset, unit_mask: np.ndarray, window_mask: np.ndarray | None = None) -> FoldDataset:
    units = ds.train_units[unit_mask]
    windows = ds.windows[window_mask] if window_mask is not None and len(ds.windows) else ds.windows.iloc[0:0]
    # dataclasses.replace keeps every other field (the D-041 exclusion mask included); positional rebuilds dropped it.
    return dataclasses.replace(ds, train_units=units, windows=windows)


INDEX_COLUMNS = ("player_id", "source", "season_guard", "date", "release_date", "season", "record_id")   # what player_index and the windows read
CROSS_STOP_SALT = 20260930      # D-067: fixed, seed-independent, so the two halves of a pair are exact complements


def cross_stop_parts(players, folds: int = 2) -> tuple[set, ...]:
    """Split the validation season's players into ``folds`` balanced parts by one fixed permutation (D-067; K-fold
    generalisation 2026-11-20). Member k of a K-member ensemble early-stops on part k and trains on the others, so every
    validation player stops exactly one member. ``folds=2`` gives exactly the D-067 halves."""
    if int(folds) < 2:
        raise ValueError("cross-stopping needs at least two parts")
    p = np.array(sorted(int(x) for x in players), dtype=np.int64)
    perm = np.random.default_rng(CROSS_STOP_SALT).permutation(len(p))
    return tuple(set(p[idx].tolist()) for idx in np.array_split(perm, int(folds)))


def cross_stop_halves(players) -> tuple[set, set]:
    """Split the validation season's players into two balanced halves by a fixed permutation (D-067)."""
    return cross_stop_parts(players, 2)


def stop_player_rule(fold_season: int, cross_stop: int | None = None, cross_stop_folds: int = 2):
    """The early-stopping players as a function of a fold's training units: every player with a validation-season
    (fold − 1) unit, or the cross-stopping part ``cross_stop`` of them (D-067). ``FoldDataset.build`` applies it before
    any statistic is fitted (review 2026-11-27, finding 4), ``run_arm`` and ``report`` share it."""
    def rule(train_units: pd.DataFrame) -> set:
        season_players = set(int(p) for p in train_units.loc[train_units["season"] == fold_season - 1, "player_id"])
        return season_players if cross_stop is None else cross_stop_parts(season_players, cross_stop_folds)[int(cross_stop)]
    return rule


def season_masks(tu: pd.DataFrame, *, train_max_season: int, stop_season: int, stop_players=None):
    """Training and early-stopping unit masks. Without ``stop_players`` the whole validation season stops training
    (registered rule); with them (D-067 cross-stopping) only those players' validation-season units stop it, and the
    other half's validation-season units join the training labels."""
    season = tu["season"].to_numpy()
    if stop_players is None:
        return season <= train_max_season, season == stop_season
    in_stop = tu["player_id"].isin(stop_players).to_numpy()
    return (season <= train_max_season) | ((season == stop_season) & ~in_stop), (season == stop_season) & in_stop


def _examples_by_season(ds: FoldDataset, *, train_max_season: int, stop_season: int, use_windows: bool, stop_players=None):
    tu = ds.train_units
    train_mask, stop_mask = season_masks(tu, train_max_season=train_max_season, stop_season=stop_season, stop_players=stop_players)
    win_mask = None
    if use_windows and len(ds.windows):
        keep = set(tu.loc[train_mask, "unit_id"])
        win_mask = ds.windows["unit_id"].isin(keep).values
    sub = _subset(ds, train_mask, win_mask)
    if (ds.excluded_rows is None) != (sub.excluded_rows is None):
        raise RuntimeError("Dataset subset lost the D-041 exclusion mask")
    train = sub.training_examples()
    stop = [e for e in _subset(ds, stop_mask).training_examples() if e.direction == "-"]
    # Stopping weights: one per unit (a single season, so player- and season-balancing coincide), rebalanced to the
    # dataset's first-season share when one is set (D-062); otherwise every stop unit weighs one, as registered.
    stop_w = stratum_weights(np.ones(len(stop)), first_year_flags(tu[stop_mask]), ds.first_year_share)
    for e, w in zip(stop, stop_w):
        e.weight = float(w)
    return train, stop


def shuffle_reconstruction_targets(examples, units: pd.DataFrame, rng: np.random.Generator) -> dict:
    """$C^{\\rm shuf}$: permute complete NCAA outcome bundles (outcome, schedule, overtime) among the
    *target units* of reconstruction windows within strata of target season × first-year status
    (D-032, D-033). Every nested window of a unit receives the same donor bundle, so no unit mixes
    donors and every bundle keeps its own support metadata. Forward examples are untouched."""
    info = units.set_index("unit_id")[["season", "first_year"]]
    recon = [i for i, e in enumerate(examples) if e.direction == "+"]
    by_unit = {}
    for i in recon:
        by_unit.setdefault(examples[i].unit_id, []).append(i)
    strata = {}
    for uid in by_unit:
        key = (int(info.loc[uid, "season"]), bool(info.loc[uid, "first_year"]))
        strata.setdefault(key, []).append(uid)
    moved_units = 0
    for key, uids in strata.items():
        if len(uids) < 2:
            continue
        perm = rng.permutation(len(uids))
        donors = [examples[by_unit[uids[j]][0]].targets for j in perm]
        for uid, bundle in zip(uids, donors):
            for i in by_unit[uid]:
                examples[i].targets = bundle
        moved_units += len(uids)
    return {"strata": len(strata), "units_shuffled": moved_units, "units_total": len(by_unit), "windows_total": len(recon)}


PRETRAIN_ARMS = {"B", "C", "C_shuf"}
RECON_ARMS = {"C", "C_shuf", "AR", "AR_shuf"}   # AR = A plus reconstruction, no pretraining; D (C + forward fine-tuning) is not implemented
SHUFFLE_ARMS = {"C_shuf", "AR_shuf"}            # D-032 shuffle; AR_shuf = AR with shuffled pairing (D-143, 2026-11-20)
ARMS = {"A", "AR", "AR_shuf", "B", "C", "C_shuf"}
BATCH_NORMALIZERS = ("weight", "size")


class NonFiniteLikelihoodError(RuntimeError):
    """A training batch produced a non-finite log-likelihood row (D-104, finding 1). The run stops and names the rows:
    every training log so far records zero such rows, so a silent filter could only hide a data or numerical fault."""


def batch_loss(lp: torch.Tensor, weight: torch.Tensor, ids, normalizer: str = "weight") -> torch.Tensor:
    """Weighted mean negative log-likelihood of one training batch. ``normalizer="weight"`` divides by the batch's weight
    sum (the registered recipe: a self-normalized estimate of the weighted objective); ``"size"`` divides by the batch
    size, the fixed normalizer when the weights average one per direction (D-104, finding 2; opt-in until a matched pair
    adopts it). A non-finite row raises ``NonFiniteLikelihoodError`` naming the offending ids."""
    finite = torch.isfinite(lp)
    if not bool(finite.all()):
        bad = [ids[i] for i in torch.nonzero(~finite).flatten().tolist()]
        raise NonFiniteLikelihoodError(f"{len(bad)} of {len(ids)} likelihood rows are non-finite in a training batch; ids {bad[:10]}")
    if normalizer not in BATCH_NORMALIZERS:
        raise ValueError(f"normalizer must be one of {BATCH_NORMALIZERS}")
    total = (weight * (-lp)).sum()
    return total / weight.sum() if normalizer == "weight" else total / float(len(weight))


def pretrain(tower, *, store, normalizer, cutoff_days: float, heldout, seed: int, epochs: int, examples_per_epoch: int,
             batch_size: int, lr: float, nodes: int, out_path: Path, excluded_rows=None, contract: dict | None = None) -> dict:
    """The registered pool recipe (D-032): next-game prediction on the fold's pool, one checkpoint. ``contract``
    (D-095) is everything the checkpoint depends on; it is stored in the manifest and its digest keys the cache."""
    from ..model.observation import OnceRoundedMinutesKernel
    from ..model.pool import MINUTES_STEP, PoolSampler, collate_pool
    from ..model.torch_likelihood import beta_binomial_logpmf
    sampler = PoolSampler(store, normalizer, cutoff_days=cutoff_days, heldout_players=heldout, seed=seed, excluded_rows=excluded_rows)
    lik = DifferentiableSeasonLikelihood(None, kernel=OnceRoundedMinutesKernel(step=MINUTES_STEP), quadrature_nodes=nodes)
    optimizer = torch.optim.Adam(tower.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    curve = []
    t0 = time.time()
    for epoch in range(epochs):
        tower.train()
        examples = sampler.sample(examples_per_epoch)
        losses, invalid = [], 0
        for group in _batches(examples, batch_size, rng):
            batch = collate_pool(group, len(tower.translator.embeddings), n_fields=len(store.schema.field_names))
            params = tower.pretrain_forward(batch)
            sb = SeasonBatch(batch["games"], batch["starts"], batch["minutes"], batch["counts"], batch["schedule"],
                             batch["overtime"].long(), batch["overtime_known"])
            lp, _ = lik.log_prob(sb, params=params)
            # Objective log p(J, M, B | G = 1, S = 1, x): with S = 1 the games factor is exactly log pi_g,
            # which is removed so the shared encoder receives no attendance gradient (D-033).
            lp = lp - torch.log(params["pi_g"])
            starts_term = beta_binomial_logpmf(sb.starts, sb.games, params["alpha_j"], params["beta_j"])
            lp = torch.where(batch["starts_known"], lp, lp - starts_term)      # unknown starter: no starts evidence
            finite = torch.isfinite(lp)
            if not bool(finite.all()):      # D-104: stop and name the rows instead of skipping them
                bad = [batch["player_id"][i] for i in torch.nonzero(~finite).flatten().tolist()]
                raise NonFiniteLikelihoodError(f"{len(bad)} of {len(lp)} pretraining likelihood rows are non-finite; players {bad[:10]}")
            loss = (-lp).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Pretraining loss became non-finite; the pool objective diverged")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tower.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        curve.append({"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else None, "invalid_rows": invalid,
                      "examples": len(examples), "seconds": time.time() - t0})
        print(json.dumps({"pretrain": curve[-1]}), file=sys.stderr, flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tower.state_dict(), out_path)
    info = {"path": str(out_path), "sha256": file_sha256(out_path), "pool_targets": len(sampler), "pool_players": sampler.n_players,
            "epochs": epochs, "examples_per_epoch": examples_per_epoch, "batch_size": batch_size, "lr": lr, "nodes": nodes,
            "minutes_step": MINUTES_STEP, "curve": curve, "seconds": time.time() - t0, "seed": seed}
    if contract is not None:
        from ..model.artifact import canonical_sha256
        info.update({"contract": contract, "contract_sha256": canonical_sha256(contract)})
    write_manifest(out_path.with_suffix(".json"), info)
    return info


def split_reconstruction_holdout(train: list, share: float, rng: np.random.Generator):
    """D-042: hold out a share of the reconstruction players entirely — their forward and reconstruction
    examples leave training — so their reconstruction windows test whether later international and
    national-team play translates into the known NCAA season for players the model has never seen."""
    player_of = lambda e: int(str(e.unit_id).split(":")[0])  # noqa: E731
    players = np.array(sorted({player_of(e) for e in train if e.direction == "+"}), dtype=np.int64)
    n = int(round(share * len(players)))
    held = set(int(p) for p in rng.choice(players, size=n, replace=False)) if n else set()
    kept = [e for e in train if player_of(e) not in held]
    test = [e for e in train if e.direction == "+" and player_of(e) in held]
    return kept, test, held


def _batches(examples, size: int, rng: np.random.Generator | None):
    order = np.arange(len(examples)) if rng is None else rng.permutation(len(examples))
    for i in range(0, len(order), size):
        yield [examples[j] for j in order[i:i + size]]


HISTORY_DROPOUT_SCOPES = ("any", "no-ncaa")


def _drop_histories(group, p: float, scope: str, rng: np.random.Generator):
    """D-097 whole-history dropout over one forward batch. Scope "any" (the first V12hd25 runs): every forward example
    with an international/national history. Scope "no-ncaa": only examples without a prior NCAA season, so each
    augmented example looks like a no-history freshman and returners keep their history and clocks. The RNG is drawn
    only for examples in scope, so "any" reproduces the first runs exactly."""
    if scope == "any":
        return [F.drop_history(e, p, rng) for e in group]
    return [e if e.ncaa.present else F.drop_history(e, p, rng) for e in group]


def _decay_lr(optimizer, factor: float) -> float:
    """D-074: multiply every parameter group's learning rate by ``factor``; returns the first group's new rate."""
    for group in optimizer.param_groups:
        group["lr"] = float(group["lr"]) * float(factor)
    return float(optimizer.param_groups[0]["lr"])


def marginal_batch(sb: SeasonBatch) -> SeasonBatch:
    """The same observations with overtime summed out: the paper's forecast target is
    $\\mathbf Y=(G,J,M,\\mathbf B)$, so scores marginalize $O$ even when training conditioned on it."""
    return SeasonBatch(sb.games, sb.starts, sb.recorded_minutes, sb.counts, sb.schedule, None, None)


def _score(likelihood, examples, *, batch_size: int, tower=None, params=None, marginal: bool = True):
    """Per-example NLL (float64) under the tower's heads or fixed params; -inf rows become inf NLL.

    ``marginal=True`` (scoring) sums overtime out; ``marginal=False`` keeps the observed-overtime
    conditioning used by the training objective.
    """
    out = np.empty(len(examples))
    i = 0
    with torch.no_grad():
        for group in _batches(examples, batch_size, None):
            batch = F.collate(group)
            sb = season_batch(batch)
            if marginal:
                sb = marginal_batch(sb)
            p = tower(batch) if tower is not None else params
            lp, _ = likelihood.log_prob(sb, params=p)
            out[i:i + len(group)] = (-lp).numpy()
            i += len(group)
    return out


def score_checked(examples, *, batch_size: int, nodes: int, tolerance: float, kernel=None, tower=None, params=None,
                  max_nodes: int = 256, marginal: bool = True) -> tuple[np.ndarray, dict]:
    """Score at ``nodes`` and verify against twice the nodes on every row; double until the registered
    quadrature tolerance holds or the node budget is exhausted (then fail loudly).

    D-095: no row leaves the check. A NaN or negative-infinite score is a numerical failure and raises with the unit
    ids. A row finite at one resolution and not the other is an unbounded quadrature gap. A positive-infinite score at
    both resolutions (the observed season given zero probability) is a valid, maximally bad score: it is returned, not
    dropped, and its units are recorded."""
    ids = [getattr(e, "unit_id", i) for i, e in enumerate(examples)]
    n = nodes
    while True:
        lik_a = DifferentiableSeasonLikelihood(None, kernel=kernel, quadrature_nodes=n)
        lik_b = DifferentiableSeasonLikelihood(None, kernel=kernel, quadrature_nodes=2 * n)
        a = np.asarray(_score(lik_a, examples, batch_size=batch_size, tower=tower, params=params, marginal=marginal), dtype=float)
        b = np.asarray(_score(lik_b, examples, batch_size=batch_size, tower=tower, params=params, marginal=marginal), dtype=float)
        invalid = np.isnan(a) | np.isnan(b) | np.isneginf(a) | np.isneginf(b)
        if invalid.any():
            bad = [ids[i] for i in np.flatnonzero(invalid)]
            raise RuntimeError(f"{len(bad)} invalid scores (NaN or -inf) at {n}/{2 * n} nodes; units {bad[:10]}")
        mismatch = np.isfinite(a) != np.isfinite(b)
        finite = np.isfinite(a) & np.isfinite(b)
        if mismatch.any():
            gap = math.inf
        else:
            gap = float(np.abs(a[finite] - b[finite]).max()) if finite.any() else 0.0
        if gap <= tolerance:
            infinite = [ids[i] for i in np.flatnonzero(np.isposinf(b))]
            return b, {"nodes": 2 * n, "checked_against": n, "max_abs_gap": gap, "within_tolerance": True,
                       "rows_checked": int(len(b)), "infinite_scores": len(infinite), "infinite_units": infinite[:50],
                       "overtime": "marginalized" if marginal else "conditioned_on_observed"}
        if 2 * n >= max_nodes:
            detail = (f"; finiteness differs between resolutions for units {[ids[i] for i in np.flatnonzero(mismatch)][:10]}"
                      if mismatch.any() else "")
            raise RuntimeError(f"Quadrature gap {gap:.3g} exceeds tolerance {tolerance:g} at {2 * n} nodes{detail}")
        n *= 2


def fit_baseline(likelihood, examples, *, batch_limit: int, seed: int, max_iter: int) -> dict:
    """Intercept-only parameters fitted on (a subsample of) the training units."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(examples))[:batch_limit]
    batch = F.collate([examples[i] for i in idx])
    sb = season_batch(batch)
    valid = likelihood._valid(sb)
    sb = sb.subset(valid.nonzero(as_tuple=False).squeeze(1))
    result = lbfgs_fit(likelihood, sb, max_iter=max_iter)
    result["rows"] = int(len(sb))
    result["invalid_dropped"] = int((~valid).sum())
    return result


PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "config" / "protocol.json"
PACKAGED_PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "protocol.json"     # the installed package's copy


def protocol_test_season() -> int:
    """The registered one-shot test season, ``experiment.test_season`` in config/protocol.json (D-095). It used to be
    inferred as the tables' last season, which would move as soon as tables carrying a later season are built. An
    installed package has no project config directory and reads its packaged copy (review 2026-11-27)."""
    path = PROTOCOL_PATH if PROTOCOL_PATH.is_file() else PACKAGED_PROTOCOL_PATH
    return int(json.loads(path.read_text())["experiment"]["test_season"])


RESUME_OPERATIONAL = ("epochs", "threads", "out")    # may change between a checkpoint and its resumption


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def check_resume_contract(saved: dict | None, current: dict) -> str:
    """Compare the checkpoint's training contract with the resuming run's (review 2026-11-27, finding 8). A mismatch in
    any recorded key — arm, seed, fold, tables, feature schema, preprocessing, held-out players, recipe — raises: the
    weights belong to a different experiment. Operational settings (``RESUME_OPERATIONAL``, e.g. a larger epoch limit) are
    not part of the contract. A checkpoint written before contracts existed cannot be checked; it is accepted with a
    warning and the run records that its resumption was unverified."""
    if saved is None:
        print(json.dumps({"warning": "resuming a checkpoint without a training contract (written before 2026-11-27); "
                                     "its arm, seed, fold and tables cannot be verified"}), file=sys.stderr, flush=True)
        return "unverified: checkpoint predates the training contract"
    differing = sorted(k for k in set(saved) | set(current) if _canonical(saved.get(k)) != _canonical(current.get(k)))
    if differing:
        raise ValueError(f"checkpoint_last.pt was written under a different training contract ({', '.join(differing)}); "
                         "refusing to resume another experiment's weights")
    return "contract matched"


def pool_settings(*, fold_season: int, seed: int, fold, pretrain_epochs: int, pretrain_examples: int, batch_size: int, lr: float,
                  nodes_train: int, base_params: dict) -> dict:
    """The pretraining settings of the pool contract. The pretraining head starts at the fitted intercepts, so their
    digest is part of the key (review 2026-11-27): runs whose baselines differ (e.g. another ``baseline_rows``) never share
    a cached pool checkpoint."""
    from ..model.artifact import canonical_sha256
    init = {k: (v.tolist() if hasattr(v, "dim") and v.dim() else float(v)) for k, v in sorted(base_params.items())}
    return {"fold": fold_season, "seed": seed, "training_cutoff": str(fold.training_cutoff.date()), "epochs": pretrain_epochs,
            "examples_per_epoch": pretrain_examples, "batch_size": batch_size, "lr": lr, "nodes": nodes_train,
            "head_initialization_sha256": canonical_sha256(init)}


def history_cohort_summary(units: pd.DataFrame, visible: np.ndarray) -> dict:
    """Which cohort definition the comparisons use, and how far it is from what the model sees (review 2026-11-27).
    The strata (``cohort_masks``) count every pre-cutoff game in the tables, including rows the D-095 row policy removes
    from the inputs; ``visible`` is the number of game rows the model receives per evaluation unit."""
    m = cohort_masks(units)
    seen = np.asarray(visible) > 0
    return {"definition": "tables: game counts released by the cutoff, every competition period (unresolved periods included)",
            "visible_rows": "game rows the model receives at the forecast cutoff (row policy and strict exclusion applied)",
            "intl_entrant_with_no_visible_games": int((m["intl_entrant"] & ~seen).sum()),
            "no_tracked_history_with_visible_games": int((m["no_tracked_history"] & seen).sum()),
            "first_year_with_no_visible_games": int((m["first_year"] & ~seen).sum())}


def run_arm(*, tables: Path, fold_season: int, arm: str, seed: int, out: Path, epochs: int = 20, batch_size: int = 256,
            lr: float = 1e-3, patience: int = 3, nodes_train: int = 24, nodes_eval: int = 32,
            max_train_units: int | None = None, baseline_rows: int = 5000, baseline_iter: int = 60,
            first_development: int = 2020, threads: int = 8, model_kind: str = "tower", allow_test: bool = False,
            quadrature_tolerance: float = 5e-5, exclude_assumed_zeros: bool = False, lambda_plus: float = 1.0,
            pretrain_epochs: int = 3, pretrain_examples: int = 60000, pretrained_dir: Path = Path("cache/pretrained"),
            recon_max_years: float | None = 4, recon_k: tuple = (1, 2, 3), resume: bool = False,
            exclude_post_first_season_logs: bool = False, recon_holdout_share: float = 0.0,
            test_registration: Path | None = None, deploy: bool = False, label_scope: str = "all",
            weighting: str = "player_balanced", first_year_share: float | None = None,
            feature_schema: str = "auto", feature_blocks=None, cross_stop: int | None = None,
            width: int = 32, hidden: int = 64, direction_film: bool = False, future_weight: float = 0.0,
            game_dropout: float = 0.0, average_last: int = 1,
            head_hidden: int = 0, attention_pool: bool = False, lr_decay: float = 1.0, train_overtime_tail: float | None = None,
            row_guard: bool = True, test_season: int | None = None, history_dropout: float = 0.0,
            static_branch: bool = False, volume_law: bool = False, summary_channel: bool = False, history_dropout_scope: str = "any", batch_normalizer: str = "weight",
            eb_shooting: bool = False, cross_stop_folds: int = 2,
            teacher_caches=None, distill_alpha: float = 0.0, distill_beta: float = 0.0, backward_reader: str = "latest",
            linked_law: bool = False, conditional_law: bool = False, target_clock: str | None = None) -> dict:
    if history_dropout_scope not in HISTORY_DROPOUT_SCOPES:
        raise ValueError(f"history_dropout_scope must be one of {HISTORY_DROPOUT_SCOPES}")
    if batch_normalizer not in BATCH_NORMALIZERS:
        raise ValueError(f"batch_normalizer must be one of {BATCH_NORMALIZERS}")
    if backward_reader not in F.READERS:
        raise ValueError(f"backward_reader must be one of {F.READERS}")
    if not (0.0 <= distill_alpha < 1.0) or distill_beta < 0:
        raise ValueError("distill_alpha must lie in [0, 1) and distill_beta be non-negative (D-109/D-110)")
    if (distill_alpha > 0 or distill_beta > 0) and not teacher_caches:
        raise ValueError("distillation weights need --teacher-cache directories")
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {sorted(ARMS)}; D (C plus forward fine-tuning) is not implemented")
    if int(cross_stop_folds) < 2:
        raise ValueError("cross_stop_folds must be at least 2")
    if cross_stop is not None and not (0 <= int(cross_stop) < int(cross_stop_folds)):
        raise ValueError(f"cross_stop must be None or 0 … {int(cross_stop_folds) - 1}")
    if model_kind not in {"tower", "aggregate"}:
        raise ValueError("model_kind must be 'tower' (reference) or 'aggregate' (feature baseline)")
    if arm in PRETRAIN_ARMS and model_kind != "tower":
        raise ValueError("Pretraining arms are defined for the reference tower")
    if direction_film and arm in PRETRAIN_ARMS:
        # Review 2026-11-27: pool batches carry no direction, so the first pool minibatch would fail; refused at startup.
        raise ValueError("direction_film is defined for supervised examples only; it cannot be combined with the pool arms B, C, C_shuf")
    out = Path(out)
    # The run directory exists from launch (status.json, epoch checkpoints); run.json marks completion (D-040).
    if (out / "run.json").exists():
        raise FileExistsError(f"Refusing to overwrite the finished run {out}")
    checkpoint_path = out / "checkpoint_last.pt"
    if out.exists() and any(out.iterdir()) and not resume:
        raise FileExistsError(f"{out} holds an unfinished run; pass resume=True (--resume) to continue it")
    out.mkdir(parents=True, exist_ok=True)

    def _status(stage: str, **extra):
        (out / "status.json").write_text(json.dumps({"stage": stage, "arm": arm, "model": model_kind, "fold": fold_season, "seed": seed,
                                                     "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}, indent=1))

    _status("data")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tab = read_tables(tables)
    units = tab["units"]
    protocol_test = protocol_test_season() if test_season is None else int(test_season)
    if deploy:
        # Deployment (D-051): train through protocol_test - 1, early-stop on protocol_test, no evaluation season. Only
        # after the one-shot test is complete; nothing is scored, so nothing needs protecting.
        if fold_season != protocol_test + 1:
            raise ValueError(f"Deployment trains for season {protocol_test + 1}; got {fold_season}")
        if test_registration is None or not Path(test_registration).is_file():
            raise ValueError("Deployment requires the completed test's registration file")
    elif fold_season >= protocol_test and allow_test:
        if test_registration is None or not Path(test_registration).is_file():
            raise ValueError("The one-shot test needs an existing registration file")
    if fold_season >= protocol_test and not allow_test and not deploy:
        raise ValueError(f"Season {protocol_test} is the one-shot test; scoring it requires the registered "
                         "one-shot decision and allow_test=True")
    test_players = (frozenset() if deploy else
                    frozenset(units.loc[(units["season"] == protocol_test) & units["intl_entrant"], "player_id"]))
    dobs = F.player_dobs(tab)
    # Feature schema (D-065; F.resolve_schema): "auto" is v10 (no provider class label) with the production blocks when the
    # tables carry them, dated by the nominal-opening clock (review 2026-11-27, findings 1 and 5); v7-v9 replicate saved runs.
    # ``target_clock`` (review 2026-11-30): None keeps the schema's clock; "realized_opening" restores the clock of earlier runs.
    fs = F.resolve_schema(feature_schema, feature_blocks, units, target_clock=target_clock)
    store = F.GameStore.from_frame(tab["games"], dobs=dobs, schema=fs, row_guard=row_guard)
    n_fields, n_static = len(fs.field_names), len(fs.static_continuous)
    fold = Fold(fold_season, "deployment" if deploy else "development" if fold_season <= 2023 else "selection" if fold_season < protocol_test else "test")
    # Memory (2026-11-20): the per-player index is read only for the reconstruction windows' dates, seasons and record ids, so it
    # is built from those columns alone (same rows, same order) instead of all 128 columns of 5M non-NCAA rows.
    index = player_index(tab["games"][[c for c in INDEX_COLUMNS if c in tab["games"].columns]])
    # Fitted preprocessing (review 2026-11-27, findings 2, 4, 6): the stopping players are fixed before any statistic is
    # fitted, and the vocabulary, normalization and strict-control statics follow FOLD_SAFE_PREPROCESSING (recorded below).
    preprocessing = dict(FOLD_SAFE_PREPROCESSING)
    stop_rule = stop_player_rule(fold_season, cross_stop, cross_stop_folds)
    ds = FoldDataset.build(tab, fold, store, test_cohort_players=test_players, index=index, seed=seed,
                           exclude_assumed_zeros=exclude_assumed_zeros, k_values=tuple(recon_k), max_years=recon_max_years,
                           exclude_post_first_season=exclude_post_first_season_logs, label_scope=label_scope,
                           weighting=weighting, first_year_share=first_year_share, backward_reader=backward_reader,
                           preprocessing=preprocessing, stop_players=stop_rule)
    store = ds.store                     # its category codes were fitted on the fold's fitting rows (finding 6)
    # Players of the stopping season are held out of the pool and of reconstruction windows (D-033): nothing
    # dated after their validation cutoff may shape the representation that scores them. Their earlier
    # units remain forward training examples (earlier labels, inputs before those units' own cutoffs).
    # D-067 cross-stopping: only the stopping half is held out; the other half's validation-season units are training labels.
    # Review 2026-11-30: the set is fixed once, from the fold's training units before any --max-train-units subsample: the
    # same set FoldDataset.build kept out of the fitted statistics is held out and stops training below.
    season_players = set(ds.train_units.loc[ds.train_units["season"] == fold_season - 1, "player_id"])
    stop_players = stop_rule(ds.train_units)
    if max_train_units is not None:
        keep = ds.train_units.sample(n=min(max_train_units, len(ds.train_units)), random_state=seed)
        ds = dataclasses.replace(ds, train_units=keep.reset_index(drop=True),
                                 windows=ds.windows[ds.windows["unit_id"].isin(set(keep["unit_id"]))])
    cross_stop_info = None if cross_stop is None else {
        "stopping_half": cross_stop, "folds": int(cross_stop_folds), "salt": CROSS_STOP_SALT, "validation_season_players": len(season_players),
        "stop_players": len(stop_players), "players_trained_from_validation_season": len(season_players - stop_players)}
    # Always held out (review 2026-11-27): the strict control has no windows, and its pool must still leave them out.
    ds = dataclasses.replace(ds, windows=ds.windows[~ds.windows["player_id"].isin(stop_players)] if len(ds.windows) else ds.windows,
                             heldout=ds.heldout | stop_players)
    if exclude_post_first_season_logs:
        # D-041 guard: the exclusion must survive every dataset rebuild above (a dropped mask reproduces arm A exactly).
        if ds.excluded_rows is None or int(ds.excluded_rows.sum()) == 0:
            raise RuntimeError("Strict control requested but no game rows are excluded")
    if future_weight > 0:
        # D-070: the auxiliary "future" target (later professional production) for training units; never for held-out players.
        ds = dataclasses.replace(ds, future=future_targets(tab, fold, ds.train_units, ds.heldout | stop_players, row_guard=row_guard))
    # Memory (2026-11-20): nothing below reads the games frame (the store holds every array the model uses); releasing it and
    # the index cuts a training's footprint from about 18 GB to a few GB, which is what limits how many fits run at once.
    del index
    tab["games"] = None
    gc.collect()
    _status("fitting")          # the table-loading memory peak is over: pooled lanes release their loading lock here
    train, stop = _examples_by_season(ds, train_max_season=fold_season - 2, stop_season=fold_season - 1, use_windows=(arm in RECON_ARMS),
                                      stop_players=None if cross_stop is None else stop_players)
    recon_holdout, recon_test = None, []
    if recon_holdout_share > 0 and arm in RECON_ARMS:
        train, recon_test, held_players = split_reconstruction_holdout(train, recon_holdout_share, np.random.default_rng(seed + 13))
        recon_holdout = {"share": recon_holdout_share, "players": len(held_players), "windows": len(recon_test),
                         "units": len({e.unit_id for e in recon_test}),
                         "definition": "reconstruction players' supervised examples held out (forward and reconstruction); their windows "
                                       "are scored after training: later international/national play -> known NCAA season",
                         "scope": ("supervised-label holdout (D-095): the players' games still enter the fold's normalization "
                                   "statistics and, for pretraining arms, the pool; not a complete player holdout")}
    shuffle_info = shuffle_reconstruction_targets(train, ds.train_units, np.random.default_rng(seed + 7)) if arm in SHUFFLE_ARMS else None
    forward_examples = [e for e in train if e.direction == "-"]
    recon_examples = [e for e in train if e.direction == "+"]
    # Realized first-season mass share per direction (D-062 bookkeeping; the registered rule gives 1/2 forward by construction).
    fy_of_unit = dict(zip(ds.train_units["unit_id"], first_year_flags(ds.train_units)))
    def _fy_share(group):
        tot = sum(e.weight for e in group)
        return float(sum(e.weight for e in group if fy_of_unit.get(e.unit_id, False)) / tot) if tot > 0 else None
    mass_shares = {"forward_first_year_mass_share": _fy_share(forward_examples),
                   "reconstruction_first_year_mass_share": _fy_share(recon_examples),
                   "stop_first_year_mass_share": _fy_share(stop)}
    stop_weights = np.array([e.weight for e in stop], dtype=float)
    stop_criterion = "first_year_share_weighted_mean" if first_year_share is not None else "unweighted_mean"
    evaluate = ds.evaluation_examples()
    if deploy and (evaluate or len(ds.eval_units)):
        raise RuntimeError("A deployment run built evaluation units; deployment scores nothing (finding 11)")
    visible = ds.visible_history_counts()      # game rows each evaluation unit's model input holds (review 2026-11-27)
    t_data = time.time() - t0
    n_fwd = sum(e.direction == "-" for e in train)
    n_rec = len(train) - n_fwd
    lambda_plus = float(lambda_plus) if arm in RECON_ARMS else 0.0
    reference = SeasonParameters()
    lik_train = DifferentiableSeasonLikelihood(None, quadrature_nodes=nodes_train)
    lik_eval = DifferentiableSeasonLikelihood(None, quadrature_nodes=nodes_eval)
    # Baseline: intercept-only, fitted on training forward units.
    t1 = time.time()
    base_model = InterceptOnlySeasonModel(reference)
    base_lik = DifferentiableSeasonLikelihood(base_model, quadrature_nodes=nodes_train)
    baseline_fit = fit_baseline(base_lik, [e for e in train if e.direction == "-"], batch_limit=baseline_rows, seed=seed, max_iter=baseline_iter)
    base_params = {k: v.detach() for k, v in base_model.constrained().items()}
    t_base = time.time() - t1
    # Tower, with heads initialized at the fitted intercepts so training starts from the baseline it must beat.
    vocab_sizes = [len(store.vocab[c]) for c in F.CATEGORICAL]
    static_sizes = [len(v) for v in ds.static_vocab.values()]
    pretrained_info = None
    if arm in PRETRAIN_ARMS:
        # One seed-matched pool checkpoint per fold, built once and reused by B, C, and C_shuf (D-032).
        from ..model.pool import CONTEXT_FIELDS
        tower = ReferenceTower(vocab_sizes, static_sizes, base_model.reference(), n_context=len(CONTEXT_FIELDS),
                               n_fields=n_fields, n_static=n_static, width=width, hidden=hidden, direction_film=direction_film,
                               future_head=future_weight > 0, head_hidden=head_hidden, attention_pool=attention_pool,
                               static_branch=static_branch, volume_law=volume_law, summary_channel=summary_channel,
                               eb_shooting=eb_shooting, linked_law=linked_law, conditional_law=conditional_law)
        # D-095: the cache key is the digest of the pool's full contract (data, preprocessing, held-out players,
        # exclusions, row policy, architecture, recipe, code), so B, C and C_shuf share a checkpoint only when it is
        # genuinely the same pretraining; anything else builds its own. Pre-D-095 checkpoints (pool_{fold}_{seed}.pt)
        # are never matched.
        from ..model import pool as pool_module, torch_likelihood as lik_module, tower as tower_module
        from ..model.artifact import canonical_sha256, code_sha256, pool_contract
        settings = pool_settings(fold_season=fold_season, seed=seed, fold=fold, pretrain_epochs=pretrain_epochs,
                                 pretrain_examples=pretrain_examples, batch_size=batch_size, lr=lr, nodes_train=nodes_train,
                                 base_params=base_params)
        contract = pool_contract(tables_sha256=tab["manifest"].get("payload_sha256"), schema=fs.describe(), store=store,
                                 normalizer=ds.normalizer, heldout=ds.heldout, excluded_rows=ds.excluded_rows,
                                 architecture=tower.architecture, vocab_sizes=vocab_sizes, static_sizes=static_sizes,
                                 n_context=len(CONTEXT_FIELDS), settings=settings,
                                 code=code_sha256(pretrain, pool_module, tower_module, lik_module, F))
        contract_sha = canonical_sha256(contract)
        ckpt = Path(pretrained_dir) / f"pool_{fold_season}_{seed}_{contract_sha[:12]}.pt"
        if ckpt.exists():
            pretrained_info = load_manifest(ckpt.with_suffix(".json"))
            if pretrained_info["sha256"] != file_sha256(ckpt):
                raise ValueError("Pretrained checkpoint does not match its manifest")
            if pretrained_info.get("contract_sha256") != contract_sha:
                raise ValueError(f"Pretrained checkpoint {ckpt.name} was built under a different contract")
        else:
            pretrained_info = pretrain(tower, store=store, normalizer=ds.normalizer, cutoff_days=float((fold.training_cutoff - pd.Timestamp("1970-01-01")).days),
                                       heldout=ds.heldout, seed=seed, epochs=pretrain_epochs, examples_per_epoch=pretrain_examples,
                                       batch_size=batch_size, lr=lr, nodes=nodes_train, out_path=ckpt, excluded_rows=ds.excluded_rows,
                                       contract=contract)
        tower.load_state_dict(torch.load(ckpt, weights_only=True))
        tower.reset_heads(base_model.reference())     # forward heads start at the fitted intercepts, as in A, same architecture (D-095)
    else:
        tower = (ReferenceTower(vocab_sizes, static_sizes, base_model.reference(), n_fields=n_fields, n_static=n_static, width=width, hidden=hidden,
                                direction_film=direction_film, future_head=future_weight > 0, head_hidden=head_hidden,
                                attention_pool=attention_pool, static_branch=static_branch, volume_law=volume_law,
                                summary_channel=summary_channel, eb_shooting=eb_shooting, linked_law=linked_law,
                                conditional_law=conditional_law) if model_kind == "tower"
                 else AggregateBaseline(vocab_sizes, static_sizes, base_model.reference(), n_fields=n_fields, n_static=n_static))
    # Distillation from cross-fitted teachers (D-109/D-110): targets are validated against this run's fold, cutoff, tables and
    # feature schema and indexed by outcome; the per-teacher alignments are training-only parameters.
    targets, align = None, None
    if teacher_caches:
        from .distill import Alignments, load_teacher_caches
        unit_player = {str(u): int(p) for u, p in zip(ds.train_units["unit_id"], ds.train_units["player_id"])}
        targets = load_teacher_caches(teacher_caches, fold_season=fold_season, training_cutoff=str(ds.fold.training_cutoff.date()),
                                      tables_sha256=tab["manifest"].get("payload_sha256"), feature_schema=fs.describe(), unit_player=unit_player)
        align = Alignments(targets.n_splits, width, targets.width) if distill_beta > 0 else None
    optimizer = torch.optim.Adam(list(tower.parameters()) + (list(align.parameters()) if align is not None else []), lr=lr)
    curve, best, best_state, bad_epochs = [], math.inf, None, 0

    def _stop_scores(scores: np.ndarray) -> tuple[float, float]:
        """(unweighted mean, first-season-share-weighted mean) over the stopping units; an infinite row makes both infinite."""
        return float(np.mean(scores)), float((stop_weights * scores).sum() / stop_weights.sum())

    base_stop = _stop_scores(_score(lik_eval, stop, batch_size=batch_size, params=base_params))
    stop_nll_base = base_stop[0] if first_year_share is None else base_stop[1]
    t2 = time.time()
    # Matched optimization (D-033): every arm takes exactly one optimizer step per forward minibatch, and the
    # forward minibatch sequence depends only on the seed, so B and C see identical forward batches; a
    # reconstruction arm adds an independently drawn, separately normalized reconstruction batch to each step.
    forward_rng = np.random.default_rng(seed)
    recon_rng = np.random.default_rng(seed + 11)
    aug_rng = np.random.default_rng(seed + 23)          # D-070 game dropout
    hist_rng = np.random.default_rng(seed + 29)         # D-097 whole-history dropout
    epoch_states = {}                                   # D-070 checkpoint averaging: epoch -> state dict
    updates = {"forward_steps": 0, "forward_examples": 0, "reconstruction_examples": 0, "lambda_plus": lambda_plus}

    def _overtime_terms(sb, params):
        # Gradient steps only: per-row term counts from the omitted Poisson mass instead of the rigorous adaptive bound
        # (which costs about thirty terms per row with unobserved overtime). None keeps the adaptive sum. Every score —
        # the stopping score, the fold score, the verification — uses the adaptive rule regardless.
        return None if train_overtime_tail is None else lik_train.overtime_terms_for_tail(sb, params["nu"], train_overtime_tail)

    def _term(batch, sel_weight, distill: bool = False):
        sb = season_batch(batch)
        found = targets.rows_for(batch["unit_id"]) if (distill and targets is not None and (distill_alpha > 0 or distill_beta > 0)) else None
        if found is None:
            params = tower(batch)
            lp, _ = lik_train.log_prob(sb, params=params, overtime_terms=_overtime_terms(sb, params))
            term = batch_loss(lp, batch["weight"], batch["unit_id"], batch_normalizer)   # D-104: a non-finite row stops the run
        else:
            # Forward minibatch with teacher targets: ℓ_other + (1 − αR) ℓ_shoot + αR·CE per unit (the makes factor leaves the
            # quadrature exactly), the registered normalizer, plus β times the per-teacher representation match (D-110).
            from .distill import distilled_rows, representation_loss, shooting_cross_entropy, student_makes_logprob
            rows, pos, omega, split = found
            u = tower.represent(batch)
            params = tower.heads(u)
            if tower.future_head is not None:
                params["future"] = tower.future_head(u).squeeze(-1)
            lp, _ = lik_train.log_prob(sb, params=params, overtime_terms=_overtime_terms(sb, params))
            has = torch.zeros(len(lp), dtype=torch.bool)
            has[torch.as_tensor(pos)] = True
            lp_makes = student_makes_logprob(params, batch["counts"])
            ce = shooting_cross_entropy(params, batch["counts"], targets, rows, pos, omega) if distill_alpha > 0 else torch.zeros_like(lp)
            term = batch_loss(-distilled_rows(lp, lp_makes, ce, has, distill_alpha), batch["weight"], batch["unit_id"], batch_normalizer)
            if align is not None:
                term = term + distill_beta * representation_loss(u, align, targets, rows, pos, omega, split, batch["weight"])
        if future_weight > 0 and "future" in params:
            known = batch["future_known"]
            if bool(known.any()):           # D-070: squared error on the standardized later-career production
                err = (params["future"][known].double() - batch["future"][known].double()) ** 2
                term = term + future_weight * err.mean()
        return sel_weight * term

    # Epoch checkpoints with optimizer and RNG state; a status record; resumption (D-040). The checkpoint carries the run's
    # training contract — experiment identity, data fingerprint, preprocessing and recipe — and a resumption must match it
    # (review 2026-11-27, finding 8). Operational settings (RESUME_OPERATIONAL) stay outside it.
    from ..model.artifact import canonical_sha256 as _sha, normalizer_sha256 as _norm_sha
    resume_contract = {
        "arm": arm, "model": model_kind, "fold": fold_season, "seed": seed, "deploy": bool(deploy), "protocol_test": protocol_test,
        "tables_payload_sha256": tab["manifest"].get("payload_sha256"), "feature_schema": fs.describe(),
        "architecture": dict(getattr(tower, "architecture", {})), "preprocessing": preprocessing,
        "normalizer_sha256": _norm_sha(ds.normalizer), "vocab_sha256": _sha(store.vocab), "static_vocab_sha256": _sha(ds.static_vocab),
        "heldout_players_sha256": _sha(sorted(int(p) for p in ds.heldout)),
        "excluded_game_rows": int(ds.excluded_rows.sum()) if ds.excluded_rows is not None else 0,
        "units": {"train_forward": n_fwd, "train_reconstruction": n_rec, "stop": len(stop), "eval": len(evaluate)},
        # the pool's contract digest (deterministic), not the checkpoint bytes; the baseline fit is implied by data, seed and recipe
        "pretraining_contract_sha256": None if pretrained_info is None else pretrained_info.get("contract_sha256"),
        "distillation": None if targets is None else {**targets.describe(), "alpha": distill_alpha, "beta": distill_beta},
        "recipe": {"batch_size": batch_size, "lr": lr, "patience": patience, "nodes_train": nodes_train, "nodes_eval": nodes_eval,
                   "max_train_units": max_train_units, "baseline_rows": baseline_rows, "baseline_iter": baseline_iter,
                   "quadrature_tolerance": quadrature_tolerance, "exclude_assumed_zeros": exclude_assumed_zeros,
                   "lambda_plus": lambda_plus, "pretrain_epochs": pretrain_epochs, "pretrain_examples": pretrain_examples,
                   "recon_max_years": recon_max_years, "recon_k": list(recon_k), "backward_reader": backward_reader,
                   "exclude_post_first_season_logs": exclude_post_first_season_logs, "recon_holdout_share": recon_holdout_share,
                   "label_scope": label_scope, "weighting": weighting, "first_year_share": first_year_share,
                   "cross_stop": cross_stop, "cross_stop_folds": int(cross_stop_folds), "future_weight": future_weight,
                   "game_dropout": game_dropout, "average_last": average_last, "lr_decay": lr_decay,
                   "train_overtime_tail": train_overtime_tail, "row_guard": bool(row_guard), "history_dropout": history_dropout,
                   "history_dropout_scope": history_dropout_scope, "batch_normalizer": batch_normalizer}}
    resume_verification = None
    epoch_start, active = 0, {"wall_seconds": 0.0, "cpu_seconds": 0.0}
    if resume and checkpoint_path.exists():
        ck = torch.load(checkpoint_path, weights_only=False)
        resume_verification = check_resume_contract(ck.get("resume_contract"), resume_contract)
        tower.load_state_dict(ck["tower"])
        if align is not None and ck.get("align") is not None:
            align.load_state_dict(ck["align"])
        optimizer.load_state_dict(ck["optimizer"])
        curve, best, best_state, bad_epochs, updates, active = ck["curve"], ck["best"], ck["best_state"], ck["bad_epochs"], ck["updates"], ck["active"]
        forward_rng.bit_generator.state = ck["forward_rng"]
        recon_rng.bit_generator.state = ck["recon_rng"]
        if "aug_rng" in ck:
            aug_rng.bit_generator.state = ck["aug_rng"]
        if "hist_rng" in ck:
            hist_rng.bit_generator.state = ck["hist_rng"]
        epoch_states = ck.get("epoch_states", {})
        torch.set_rng_state(ck["torch_rng"])
        epoch_start = int(ck["epoch"])
        print(json.dumps({"fold": fold_season, "arm": arm, "resumed_after_epoch": epoch_start, "best_stop_nll": best}), file=sys.stderr, flush=True)

    def _checkpoint(done: int):
        torch.save({"tower": tower.state_dict(), "optimizer": optimizer.state_dict(), "epoch": done, "curve": curve, "best": best,
                    "align": None if align is None else align.state_dict(),
                    "best_state": best_state, "bad_epochs": bad_epochs, "updates": updates, "active": active,
                    "forward_rng": forward_rng.bit_generator.state, "recon_rng": recon_rng.bit_generator.state,
                    "aug_rng": aug_rng.bit_generator.state, "hist_rng": hist_rng.bit_generator.state, "epoch_states": epoch_states,
                    "torch_rng": torch.get_rng_state(), "resume_contract": resume_contract}, checkpoint_path)
        best_epoch = min(curve, key=lambda c: c["stop_nll"])["epoch"] if curve else None
        _status("training", epochs_completed=done, epochs_max=epochs, patience=patience, best_epoch=best_epoch,
                best_stop_nll=(best if curve else None), bad_epochs=bad_epochs, active_wall_seconds=active["wall_seconds"],
                active_cpu_seconds=active["cpu_seconds"], last_checkpoint=time.strftime("%Y-%m-%dT%H:%M:%S"), forward_steps=updates["forward_steps"])

    for epoch in range(epoch_start, epochs):
        tower.train()
        t_epoch, c_epoch = time.time(), time.process_time()
        losses, invalid = [], 0        # invalid_rows stays in the curve for readers of older logs; since D-104 a non-finite row stops the run
        recon_order = recon_rng.permutation(len(recon_examples)) if (lambda_plus > 0 and recon_examples) else None
        recon_pos = 0
        for group in _batches(forward_examples, batch_size, forward_rng):
            if history_dropout > 0:          # D-097: whole-history dropout on forward examples (own RNG stream)
                group = _drop_histories(group, history_dropout, history_dropout_scope, hist_rng)
            if game_dropout > 0:
                group = [F.drop_games(e, game_dropout, aug_rng) for e in group]
            loss = _term(F.collate(group), 1.0, distill=True)
            updates["forward_steps"] += 1
            updates["forward_examples"] += len(group)
            if recon_order is not None:
                if recon_pos + batch_size > len(recon_order):
                    recon_order, recon_pos = recon_rng.permutation(len(recon_examples)), 0
                rgroup = [recon_examples[j] for j in recon_order[recon_pos:recon_pos + batch_size]]
                recon_pos += batch_size
                if game_dropout > 0:
                    rgroup = [F.drop_games(e, game_dropout, aug_rng) for e in rgroup]
                aux = _term(F.collate(rgroup), lambda_plus)
                loss = loss + aux
                updates["reconstruction_examples"] += len(rgroup)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tower.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        tower.eval()
        stop_mean, stop_weighted = _stop_scores(_score(lik_eval, stop, batch_size=batch_size, tower=tower))   # marginal, like the reported score
        stop_nll = stop_mean if first_year_share is None else stop_weighted     # the selection criterion (D-062)
        curve.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "stop_nll": stop_nll, "stop_nll_unweighted": stop_mean,
                      "stop_nll_first_year_weighted": stop_weighted, "invalid_rows": invalid,
                      "seconds": time.time() - t2, "wall_seconds": time.time() - t_epoch, "cpu_seconds": time.process_time() - c_epoch})
        active["wall_seconds"] += curve[-1]["wall_seconds"]
        active["cpu_seconds"] += curve[-1]["cpu_seconds"]
        print(json.dumps({"fold": fold_season, "arm": arm, "model": model_kind, **curve[-1]}), file=sys.stderr, flush=True)
        if stop_nll < best - 1e-6:
            best, bad_epochs = stop_nll, 0
            best_state = {k: v.detach().clone() for k, v in tower.state_dict().items()}
        else:
            bad_epochs += 1
            if lr_decay < 1.0:
                _decay_lr(optimizer, lr_decay)        # D-074: a smaller step on a plateau, before patience runs out
        curve[-1]["lr"] = float(optimizer.param_groups[0]["lr"])
        if average_last > 1:
            epoch_states[epoch + 1] = {k: v.detach().clone() for k, v in tower.state_dict().items()}
        _checkpoint(epoch + 1)
        if bad_epochs >= patience:
            break
    _status("scoring", epochs_completed=len(curve), best_stop_nll=best, active_wall_seconds=active["wall_seconds"], active_cpu_seconds=active["cpu_seconds"])
    averaging = None
    if average_last > 1 and curve:
        # D-070: average the weights of the ``average_last`` epochs ending at the best epoch; keep it if the stopping score improves.
        best_epoch = min(curve, key=lambda c: c["stop_nll"])["epoch"]
        window = [e for e in range(best_epoch - average_last + 1, best_epoch + 1) if e in epoch_states]
        if len(window) >= 2:
            avg = {k: (sum(epoch_states[e][k].double() for e in window) / len(window)).to(best_state[k].dtype) for k in best_state}
            tower.load_state_dict(avg)
            tower.eval()
            s_mean, s_w = _stop_scores(_score(lik_eval, stop, batch_size=batch_size, tower=tower))
            avg_stop = s_mean if first_year_share is None else s_w
            averaging = {"window_epochs": window, "stop_nll_best_epoch": best, "stop_nll_averaged": avg_stop, "used": bool(avg_stop < best)}
            if avg_stop < best:
                best_state, best = avg, avg_stop
    tower.load_state_dict(best_state)
    tower.eval()
    # Quadrature verification of the selected model on the stopping set (training nodes vs double).
    _, stop_quadrature = score_checked(stop, batch_size=batch_size, nodes=nodes_train, tolerance=quadrature_tolerance, tower=tower)
    if evaluate:
        # Scoring of the fold season: verified quadrature, plus the kernel sensitivity probe (D-026).
        nll_tower, eval_quadrature = score_checked(evaluate, batch_size=batch_size, nodes=nodes_eval, tolerance=quadrature_tolerance, tower=tower)
        nll_base, base_quadrature = score_checked(evaluate, batch_size=batch_size, nodes=nodes_eval, tolerance=quadrature_tolerance, params=base_params)
        # The training objective's conditioned score is kept for reference; the reported metric is the marginal.
        nll_tower_conditioned = _score(DifferentiableSeasonLikelihood(None, quadrature_nodes=eval_quadrature["nodes"]), evaluate,
                                       batch_size=batch_size, tower=tower, marginal=False)
        probe_kernel = SummedRoundingSensitivityKernel()
        nll_tower_probe = _score(DifferentiableSeasonLikelihood(None, kernel=probe_kernel, quadrature_nodes=eval_quadrature["nodes"]),
                                 evaluate, batch_size=batch_size, tower=tower)
        probe_finite = np.isfinite(nll_tower) & np.isfinite(nll_tower_probe)
        kernel_sensitivity = {"kernel": probe_kernel.registration_id, "sd_multiple": probe_kernel.sd_multiple,
                              "normalized": False,
                              "reading": ("numerical probe, not a likelihood: the widened cells overlap, so the probe's mass over "
                                          "recorded totals exceeds one and its gap is not a comparison of distributions (D-095)"),
                              "mean_abs_gap": float(np.abs(nll_tower - nll_tower_probe)[probe_finite].mean()),
                              "max_abs_gap": float(np.abs(nll_tower - nll_tower_probe)[probe_finite].max()),
                              "mean_gap_probe_minus_once": float((nll_tower_probe - nll_tower)[probe_finite].mean())}
        masks = cohort_masks(ds.eval_units)
        # D-095: every evaluation unit enters the summaries; an infinite score (zero probability for the observed
        # season) makes its means infinite instead of silently leaving the comparison.
        finite = np.isfinite(nll_tower) & np.isfinite(nll_base)
        summary = {}
        for name in ["all"] + STRATA:
            m = np.ones(len(nll_tower), dtype=bool) if name == "all" else masks[name]
            n = int(m.sum())
            with np.errstate(invalid="ignore"):
                diff = nll_base[m] - nll_tower[m]
                # Review 2026-11-27: each model's zero-probability rows are counted; an infinite mean is kept and written
                # as an explicit "+inf"/"-inf" (serialization.encode_nonfinite), never dropped from the cohort.
                summary[name] = {"n": n, "nonfinite": int((m & ~finite).sum()),
                                 "zero_probability_tower": int(np.isposinf(nll_tower[m]).sum()),
                                 "zero_probability_baseline": int(np.isposinf(nll_base[m]).sum()),
                                 "nll_tower": float(nll_tower[m].mean()) if n else None,
                                 "nll_baseline": float(nll_base[m].mean()) if n else None,
                                 "gain_vs_baseline": float(diff.mean()) if n else None,
                                 "gain_se": float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else None}
        cohort_definition = history_cohort_summary(ds.eval_units, visible)
        per_unit = pd.DataFrame({"unit_id": ds.eval_units["unit_id"].values, "nll_tower": nll_tower, "nll_baseline": nll_base,
                                 "nll_tower_conditioned_overtime": nll_tower_conditioned, **{k: v for k, v in masks.items()},
                                 "visible_history_games": visible})
    else:   # deployment: no evaluation season
        eval_quadrature = base_quadrature = kernel_sensitivity = cohort_definition = None
        summary = {}
        finite = np.zeros(0, dtype=bool)
        per_unit = pd.DataFrame(columns=["unit_id", "nll_tower", "nll_baseline", "nll_tower_conditioned_overtime"])
    out.mkdir(parents=True, exist_ok=True)
    per_unit.to_csv(out / "per_unit.csv", index=False)
    torch.save(best_state, out / "tower_state.pt")
    if align is not None:                                     # training-only per-teacher alignments, kept for inspection (D-110)
        torch.save(align.state_dict(), out / "alignments.pt")
    # D-095: one artifact with everything needed to apply the model as fitted (weights, architecture, schema, vocabularies,
    # normalizer, row policy, season roles, table identity, conventions); reports and forecasts restore from it.
    from ..model.artifact import FittedModel, canonical_sha256, code_sha256, save_fitted_model
    from ..model import torch_likelihood as lik_module, tower as tower_module
    from ..model.pool import CONTEXT_FIELDS as _CONTEXT
    fitted = FittedModel(
        model_kind=model_kind,
        constructor={"vocab_sizes": vocab_sizes, "static_sizes": static_sizes,
                     "n_context": len(_CONTEXT) if arm in PRETRAIN_ARMS else 0, "n_fields": n_fields, "n_static": n_static,
                     "architecture": dict(getattr(tower, "architecture", {}))},
        state_dict=best_state, feature_schema={**fs.describe(), "missing_game_fields": list(store.missing_fields)},
        vocab=store.vocab, static_vocab=ds.static_vocab, normalizer=ds.normalizer, row_guard=bool(row_guard),
        summary_normalizer=ds.summary_normalizer,
        seasons={"fold": fold_season, "train_through": fold_season - 2, "stop": fold_season - 1, "protocol_test": protocol_test,
                 "deploy": bool(deploy), "cross_stop": cross_stop, "cross_stop_folds": int(cross_stop_folds)},
        tables_manifest={"payload_sha256": tab["manifest"].get("payload_sha256"),
                         "tables": {k: v["sha256"] for k, v in tab["manifest"]["tables"].items()}},
        data_policy={"normalizer_exclusion": True, "post_first_season_logs_excluded": bool(exclude_post_first_season_logs),
                     "label_scope": label_scope, "heldout_players": len(ds.heldout),
                     "heldout_players_sha256": canonical_sha256(sorted(int(p) for p in ds.heldout)), "preprocessing": preprocessing},
        conventions={"score": "marginal NLL of (G, J, M, B), overtime summed out", "minutes_kernel": "once-rounded season total",
                     "eval_quadrature_nodes": int(eval_quadrature["nodes"]) if eval_quadrature else int(nodes_eval),
                     "schedule": "realized S (scenario)", "foul_limit_per_game": 5},
        baseline_parameters={k: (v.tolist() if v.dim() else float(v)) for k, v in base_params.items()},
        code=code_sha256(F, tower_module, lik_module))
    artifact_info = {"path": "model_artifact.pt", "sha256": save_fitted_model(out / "model_artifact.pt", fitted),
                     "format": fitted.format}
    if recon_holdout is not None and recon_test:
        # D-042: translation test on unseen players — their NCAA season predicted from their later play alone.
        r_tower = np.asarray(_score(lik_eval, recon_test, batch_size=batch_size, tower=tower), dtype=float)
        r_base = np.asarray(_score(lik_eval, recon_test, batch_size=batch_size, params=base_params), dtype=float)
        info = ds.train_units.drop_duplicates("unit_id").set_index("unit_id")[["player_id", "season", "first_year", "intl_history",
                                                                               "n_intl_games", "n_national_games", "nationality"]]
        rows = pd.DataFrame({"unit_id": [e.unit_id for e in recon_test], "k": [str(e.k) for e in recon_test],
                             "n_games": [int(e.intl.x.shape[0]) for e in recon_test], "nll_tower": r_tower, "nll_baseline": r_base})
        rows = rows.join(info, on="unit_id")
        rows.to_csv(out / "recon_heldout.csv", index=False)
        ok = np.isfinite(r_tower) & np.isfinite(r_base)
        d = r_base - r_tower
        fy = rows["first_year"].to_numpy(dtype=bool, na_value=False) & ok
        recon_holdout.update({"nll_tower": float(r_tower[ok].mean()), "nll_baseline": float(r_base[ok].mean()),
                              "gain_vs_baseline": float(d[ok].mean()), "gain_se": float(d[ok].std(ddof=1) / math.sqrt(ok.sum())) if ok.sum() > 1 else None,
                              "first_year_windows": int(fy.sum()), "first_year_nll_tower": float(r_tower[fy].mean()) if fy.any() else None,
                              "first_year_nll_baseline": float(r_base[fy].mean()) if fy.any() else None,
                              "first_year_gain": float(d[fy].mean()) if fy.any() else None,
                              "first_year_gain_se": float(d[fy].std(ddof=1) / math.sqrt(fy.sum())) if fy.sum() > 1 else None})
    payload = {
        "kind": "arm_run", "arm": arm, "model": model_kind, "fold": fold_season, "seed": seed, "tables": str(tables),
        "parameters": int(sum(p.numel() for p in tower.parameters())),
        "config": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "patience": patience, "nodes_train": nodes_train,
                   "nodes_eval": nodes_eval, "max_train_units": max_train_units, "half_life_years": F.HALF_LIFE_YEARS,
                   "train_seasons_through": fold_season - 2, "stop_season": fold_season - 1,
                   "schedule": "realized_S_scenario (likelihood condition only; encoder sees prior-season games)",
                   "score_definition": "marginal NLL of (G, J, M, B) with overtime summed out (paper eq. observation); "
                                       "training conditions on observed overtime where certified",
                   "exclude_assumed_zeros": exclude_assumed_zeros, "lambda_plus": lambda_plus, "deploy": deploy, "label_scope": label_scope,
                   "weighting": weighting, "first_year_share": first_year_share, "stop_criterion": stop_criterion,
                   # the clock is named even when it is the realized opening (review 2026-11-30, --target-clock); describe()
                   # already carries the nominal clock, so the record of a default fit is unchanged
                   "feature_schema": {**fs.describe(), "target_clock": fs.target_clock, "missing_game_fields": list(store.missing_fields)},
                   "architecture": getattr(tower, "architecture", dict(ARCHITECTURE_DEFAULTS)),
                   "train_overtime_tail": train_overtime_tail, "future_weight": future_weight, "game_dropout": game_dropout, "history_dropout": history_dropout, "history_dropout_scope": history_dropout_scope, "average_last": average_last, "lr_decay": lr_decay,
                   "batch_normalizer": batch_normalizer,     # D-104: "weight" is the registered recipe; "size" is opt-in until a matched pair adopts it
                   "distillation": None if targets is None else {**targets.describe(), "alpha": distill_alpha, "beta": distill_beta,
                                                                  "caches": [str(c) for c in teacher_caches], "shooting_cross_entropy": "exact finite sums (D-109 item 5)"},
                   "post_first_season_logs": ("excluded from every input channel, the pool and reconstruction (D-041 strict control)"
                                              if exclude_post_first_season_logs else "included"),
                   "excluded_game_rows": int(ds.excluded_rows.sum()) if ds.excluded_rows is not None else 0,
                   "normalizer_exclusion": True,     # D-072/D-078: the normalization statistics exclude the same rows as the inputs
                   "preprocessing": preprocessing,   # review 2026-11-27: the fitted-preprocessing rules (dataset.FOLD_SAFE_PREPROCESSING)
                   "resume": {"resumed_after_epoch": epoch_start if resume_verification else None, "verification": resume_verification},
                   "row_guard": bool(row_guard),     # D-095: unresolved competition periods excluded from every store consumer
                   "protocol_test_season": protocol_test,
                   "reconstruction_windows": {"max_years": recon_max_years, "k_values": [k for k in recon_k],
                                              "reader": backward_reader,       # D-109: "latest" (registered) or "near"
                                              "horizon": "training cutoff" if recon_max_years is None else f"{recon_max_years} years after the season end",
                                              "windows": int(len(ds.windows)), "units": int(ds.windows["unit_id"].nunique()) if len(ds.windows) else 0},
                   "pretraining": pretrained_info, "shuffle": shuffle_info, "updates": updates,
                   "stop_players_held_out_of_pool_and_reconstruction": len(stop_players), "cross_stop": cross_stop_info,
                   "matching": "one optimizer step per forward minibatch; forward batch order fixed by seed; "
                               "reconstruction batch of the same size added per step, separately normalized",
                   "tables_manifest": {"payload_sha256": tab["manifest"].get("payload_sha256"),
                                       "tables": {k: v["sha256"] for k, v in tab["manifest"]["tables"].items()}},
                   "minutes_kernel": "once-rounded season total (working approximation; see kernel_sensitivity)",
                   "parameter_floors": PARAMETER_FLOORS, "quadrature_tolerance": quadrature_tolerance},
        "numerical": {"stop_set_quadrature": stop_quadrature, "eval_quadrature": eval_quadrature,
                      "baseline_quadrature": base_quadrature, "kernel_sensitivity": kernel_sensitivity},
        "reconstruction_heldout": recon_holdout,
        "artifact": artifact_info,
        "test_registration":({"path": str(test_registration), "sha256": file_sha256(Path(test_registration))} if test_registration else None),
        "counts": {"train_forward": n_fwd, "train_reconstruction": n_rec, "stop_units": len(stop), "eval_units": len(evaluate),
                   "eval_invalid": int((~finite).sum()), **mass_shares,
                   "future_targets": int(sum(bool(e.targets.get("future_known", False)) for e in train))},
        "baseline": {"fit": baseline_fit, "parameters": {k: (v.tolist() if v.dim() else float(v)) for k, v in base_params.items()},
                     "stop_nll": stop_nll_base, "stop_nll_unweighted": base_stop[0], "stop_nll_first_year_weighted": base_stop[1]},
        "training": {"curve": curve, "best_stop_nll": best, "epochs_run": len(curve), "seconds": time.time() - t2, "averaging": averaging},
        "timing": {"data_seconds": t_data, "baseline_seconds": t_base, "total_seconds": time.time() - t0},
        "evaluation": summary,
        "evaluation_cohort_definition": cohort_definition,
    }
    # Review 2026-11-27 (finding 10): an infinite score is a valid, maximally bad result; strict JSON cannot hold it, so every
    # non-finite number is written as an explicit "+inf", "-inf" or "nan" instead of failing at the very end of a fit.
    from ..serialization import encode_nonfinite
    payload = encode_nonfinite(payload)
    write_manifest(out / "run.json", payload)
    _status("done", epochs_completed=len(curve), best_stop_nll=encode_nonfinite(best), active_wall_seconds=active["wall_seconds"],
            active_cpu_seconds=active["cpu_seconds"], total_seconds=time.time() - t0)
    return payload
