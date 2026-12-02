"""Small command surface for the first implementation milestone."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .serialization import to_jsonable
from .specification import verify_specification


def _write_new(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(to_jsonable(result), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)


PACKAGED_PROTOCOL_PATH = Path(__file__).resolve().parent / "protocol.json"     # the installed package's copy (review 2026-11-27)


def read_protocol(project: Path) -> dict:
    """The registered protocol: the project's config/protocol.json, else the package's copy — the fallback
    ``experiments.train.protocol_test_season`` uses (review 2026-11-30). A public clone or an installed package has no
    config directory."""
    path = Path(project) / "config" / "protocol.json"
    return json.loads((path if path.is_file() else PACKAGED_PROTOCOL_PATH).read_text())


def spec_lag(spec: dict, project: Path) -> int:
    protocol = json.loads((project / "config" / "protocol.json").read_text())
    return int(protocol["calendar"]["assumed_provider_lag_days"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fpp", description="International-to-NCAA reference implementation")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="Project root with paper and protocol")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify-spec", help="Verify the frozen paper and decision pins")
    audit = sub.add_parser("audit-db", help="Inspect SQLite schema read-only; does not read outcome values")
    audit.add_argument("--db", type=Path, required=True)
    audit.add_argument("--out", type=Path)
    smoke = sub.add_parser("smoke", help="Sample and score synthetic seasons; no model training")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.add_argument("--seed", type=int, default=20260901)
    smoke.add_argument("--draws", type=int, default=200)
    smoke.add_argument("--score-first", type=int, default=3)
    smoke.add_argument("--schedule", type=int, default=32)
    grad = sub.add_parser("gradcheck", help="Validate the differentiable likelihood against the reference (needs torch)")
    grad.add_argument("--out", type=Path, required=True)
    grad.add_argument("--seed", type=int, default=20260901)
    grad.add_argument("--batch-size", type=int, default=256)
    grad.add_argument("--schedule", type=int, default=32)
    grad.add_argument("--nodes", type=int, default=32)
    rec = sub.add_parser("recovery", help="Intercept-only parameter recovery on simulated observations (needs torch)")
    rec.add_argument("--out", type=Path, required=True)
    rec.add_argument("--seed", type=int, default=20260901)
    rec.add_argument("--n-train", type=int, default=400)
    rec.add_argument("--n-test", type=int, default=300)
    rec.add_argument("--schedule", type=int, default=32)
    rec.add_argument("--nodes", type=int, default=32)
    rec.add_argument("--max-iter", type=int, default=200)
    build = sub.add_parser("build-tables", help="Assemble games/units/periods from the upstream stores (read-only) into parquet")
    build.add_argument("--out", type=Path, required=True, help="New directory for the tables and manifest")
    build.add_argument("--first-season", type=int, default=2003)
    build.add_argument("--last-season", type=int, default=2026)
    build.add_argument("--stores", type=Path, help="with --source stores: JSON mapping of store names to frozen copies; "
                       "defaults to cache/snapshots/stores_v19 (sibling projects' live databases are refused)")
    build.add_argument("--source", choices=["stores", "portal"], default="portal",
                       help="D-135 and the ecosystem rule of 2026-11-18: 'portal' (default) reads portal_pivot_db or a frozen "
                            "copy of its db/ directory (--portal-db); 'stores' only reproduces archived builds from frozen copies")
    build.add_argument("--portal-db", type=Path, default=None, help="the portal's db/ directory or a frozen copy of it")
    build.add_argument("--dob-rule", choices=["provider", "pre_college"], default="provider",
                       help="D-137: 'pre_college' keeps a birth date only when a source showed it before college (portal only)")
    build.add_argument("--intl-ratings-refit", action="store_true",
                       help="D-144: kenpom's international team ratings were refitted on the provider's seasons (verified import); "
                            "without it, ratings for league-seasons in intl.season_repairs are left missing")
    build.add_argument("--intl-shifts-refit", action="store_true",
                       help="D-144: intl_approx_rapm's league calibration shifts were refitted on the provider's seasons; without it, "
                            "shifts for repaired league-seasons are left missing")
    counts = sub.add_parser("fold-counts", help="Per-fold unit, window, and pool counts from assembled tables")
    counts.add_argument("--tables", type=Path, required=True)
    counts.add_argument("--out", type=Path, required=True)
    counts.add_argument("--first-development", type=int, default=2020)
    train = sub.add_parser("train", help="Train and score one arm on one rolling fold (needs torch, pandas)")
    train.add_argument("--tables", type=Path, required=True)
    train.add_argument("--fold", type=int, required=True)
    train.add_argument("--arm", choices=["A", "AR", "AR_shuf", "B", "C", "C_shuf"], default="A",
                       help="A forward; AR = A + reconstruction (no pretraining); AR_shuf = AR with shuffled pairing (D-143); "
                            "B pretrained; C = B + reconstruction; C_shuf control")
    train.add_argument("--lambda-plus", type=float, default=1.0, help="reconstruction weight for C, C_shuf, AR, AR_shuf (grid {0.1, 0.3, 1})")
    train.add_argument("--pretrain-epochs", type=int, default=3)
    train.add_argument("--pretrain-examples", type=int, default=60000)
    train.add_argument("--model", choices=["tower", "aggregate"], default="tower", help="reference tower or the aggregated-feature baseline")
    train.add_argument("--seed", type=int, default=20260901)
    train.add_argument("--out", type=Path, required=True, help="New run directory")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--nodes-train", type=int, default=24)
    train.add_argument("--nodes-eval", type=int, default=32)
    train.add_argument("--max-train-units", type=int)
    train.add_argument("--baseline-rows", type=int, default=5000)
    train.add_argument("--exclude-assumed-zeros", action="store_true",
                       help="sensitivity arm: drop provider-consistent zero-appearance labels from training (D-028)")
    train.add_argument("--recon-horizon-years", default="4",
                       help="reconstruction horizon after the NCAA season end in years (registered default 4, D-021); "
                            "'none' admits every post-NCAA game released by the training cutoff (D-038)")
    train.add_argument("--recon-k", default="1,2,3",
                       help="nested window sizes in post-NCAA seasons, comma-separated; 'all' adds one window over every admissible season")
    train.add_argument("--label-scope", choices=["all", "first_year"], default="all",
                       help="training labels: every NCAA season (registered, D-021/D-023) or first D1 seasons only, forward and reconstruction (D-060)")
    train.add_argument("--weighting", choices=["player_balanced", "season_balanced"], default="player_balanced",
                       help="loss weights per direction: the registered player-balanced rule, or every unit equal (D-062)")
    train.add_argument("--first-year-share", default="natural",
                       help="D-062: mass share of first-season units per direction (e.g. 0.5), also the early-stopping weighting; "
                            "'natural' keeps the base weights")
    train.add_argument("--feature-schema", choices=["auto", "v7", "v8", "v9", "v10"], default="auto",
                       help="'auto' = v10 (no provider class label; review 2026-11-27) with the production blocks when the tables carry "
                            "them; v7-v9 read the after-the-fact class label and exist to replicate saved runs, so name them explicitly")
    train.add_argument("--feature-blocks", default=None,
                       help="v9 blocks, comma-separated (default: all): prior_league, usage, destination, intl_rapm, on3")
    train.add_argument("--target-clock", choices=["nominal_opening", "realized_opening"], default=None,
                       help="date the encoder measures distances to the target season from (review 2026-11-27, finding 5). Default: "
                            "the schema's clock (nominal_opening for auto and v10, realized_opening for v7-v9); 'realized_opening' "
                            "with v10 replicates the v10 fits made before 2026-11-27")
    train.add_argument("--cross-stop", type=int, default=None,
                       help="D-067: early-stop on this part (0 … folds-1) of the validation season's players (fixed split); the "
                            "other parts train. Run every part and pool the fits; the test season stays fully held out")
    train.add_argument("--cross-stop-folds", type=int, default=2,
                       help="number of fixed parts for --cross-stop (2 = the D-067 halves; 5 = the K = 5 ensemble, 2026-11-20)")
    train.add_argument("--width", type=int, default=32, help="D-070: representation width (registered 32)")
    train.add_argument("--hidden", type=int, default=64, help="D-070: MLP hidden size (registered 64)")
    train.add_argument("--direction-film", action="store_true", help="D-070: direction-conditioned scale and shift in the translator")
    train.add_argument("--future-weight", type=float, default=0.0, help="D-070: weight of the later-career auxiliary target (0 = off)")
    train.add_argument("--game-dropout", type=float, default=0.0, help="D-070: drop each game of a channel with this probability during training")
    train.add_argument("--average-last", type=int, default=1, help="D-070: average the weights of this many epochs ending at the best (1 = off)")
    train.add_argument("--head-hidden", type=int, default=0, help="D-074: GELU hidden layer of this size before the outcome heads (0 = registered linear heads)")
    train.add_argument("--attention-pool", action="store_true", help="D-074: learned attention mean over the games in each channel's fusion input")
    train.add_argument("--summary-channel", action="store_true",
                       help="D-139: season summaries (lower-division seasons, Division I seasons without logs, international seasons without "
                            "box scores) enter a summary encoder beside the game channels (tables v21 and later)")
    train.add_argument("--eb-shooting", action="store_true",
                       help="D-141 (after Daly-Grafstein & Bornn 2019): each channel's total makes and attempts per shot type, shrunk "
                            "toward a learned prior mean with a learned strength in attempts, join the channel fusion")
    train.add_argument("--linked-season", action="store_true",
                       help="D-147: the linked season law — the minutes share's mean moves with the season's appearances and starts, "
                            "and each per-40 rate with minutes per game (twelve learned scalars starting at 0, the law without links)")
    train.add_argument("--conditional-season", action="store_true",
                       help="D-147 amendment: the conditional season law — starts depend on appearances, the minutes share on "
                            "appearances and starts, each per-40 rate on minutes per game, through per-player coefficients on "
                            "a fixed hat basis (72 per player-season, map initialized at 0, the law without dependence)")
    train.add_argument("--shooting-law", choices=["fixed", "volume"], default="fixed",
                       help="D-130: 'volume' lets accuracy move with the season's attempts (three learned scalars, one per shot type); "
                            "'fixed' is the law of every earlier run")
    train.add_argument("--train-overtime-tail", type=float, default=None,
                       help="gradient steps only: sum overtime for rows with unobserved overtime until the omitted Poisson mass is below this (e.g. 1e-10) "
                            "instead of the rigorous adaptive bound; every score keeps the adaptive rule (default: off)")
    train.add_argument("--lr-decay", type=float, default=1.0, help="D-074: multiply the learning rate by this factor at every epoch without improvement (1 = off)")
    train.add_argument("--history-dropout", type=float, default=0.0,
                       help="D-097: remove a forward example's whole international/national history with this probability during training")
    train.add_argument("--history-dropout-scope", choices=["any", "no-ncaa"], default="any",
                       help="D-097: 'any' drops the history of every forward example that has one; 'no-ncaa' only of examples without a prior NCAA season")
    train.add_argument("--static-branch", action="store_true",
                       help="D-097: static-only branch trained by forward examples, blended with the history representation by an evidence gate")
    train.add_argument("--batch-normalizer", choices=["weight", "size"], default="weight",
                       help="D-104: divide each minibatch's weighted loss by its weight sum (registered) or by the batch size "
                            "(fixed normalizer; opt-in until a matched pair adopts it)")
    train.add_argument("--backward-reader", choices=["latest", "near"], default="latest",
                       help="D-109: how reconstruction windows are read: 'latest' (registered: recency back from the latest game, cap keeps "
                            "the latest) or 'near' (recency forward from the earliest post-target game, cap keeps the nearest to the season)")
    train.add_argument("--no-row-guard", dest="row_guard", action="store_false",
                       help="D-095: keep the pre-D-095 rows (unresolved competition periods still reach forward histories, "
                            "normalization and the pool); only for exact pairing with runs trained before D-095")
    train.add_argument("--deploy", action="store_true",
                       help="deployment (D-051): fold = test season + 1, train through the test season - 1, early-stop on the test season, no evaluation")
    train.add_argument("--teacher-cache", type=Path, nargs="+", default=None,
                       help="D-109/D-110: teacher directories (one per cross-fitting split) whose targets distil into this student")
    train.add_argument("--distill-alpha", type=float, default=0.0,
                       help="D-109: share of a paired unit's shooting loss replaced by the teacher cross-entropy, in [0, 1)")
    train.add_argument("--distill-beta", type=float, default=0.0, help="D-110: weight of the per-teacher representation match")
    teacher = sub.add_parser("teacher", help="D-110: train a cross-fitted future-informed teacher on one split and write targets for the held-out split")
    teacher.add_argument("--tables", type=Path, required=True)
    teacher.add_argument("--fold", type=int, required=True)
    teacher.add_argument("--splits", type=int, default=2, help="number of player splits (cross-fitting)")
    teacher.add_argument("--split", type=int, required=True, help="the held-out split this teacher writes targets for")
    teacher.add_argument("--no-future", dest="use_future", action="store_false", help="the no-future twin D⁰: the later-career branch is never read")
    teacher.add_argument("--seed", type=int, default=20260901)
    teacher.add_argument("--out", type=Path, required=True, help="New teacher directory")
    teacher.add_argument("--epochs", type=int, default=20)
    teacher.add_argument("--batch-size", type=int, default=256)
    teacher.add_argument("--lr", type=float, default=1e-3)
    teacher.add_argument("--nodes-train", type=int, default=24)
    teacher.add_argument("--threads", type=int, default=8)
    teacher.add_argument("--feature-schema", choices=["auto", "v7", "v8", "v9", "v10"], default="auto")
    teacher.add_argument("--feature-blocks", default=None)
    teacher.add_argument("--no-row-guard", dest="row_guard", action="store_false")
    teacher.add_argument("--recon-horizon-years", default="none")
    teacher.add_argument("--recon-k", default="1,2,3,all")
    teacher.add_argument("--backward-reader", choices=["latest", "near"], default="latest")
    teacher.add_argument("--width", type=int, default=32)
    teacher.add_argument("--hidden", type=int, default=64)
    teacher.add_argument("--teacher-lambda", type=float, default=1.0,
                         help="D-110: weight of the window (future-informed) term against the missing-view term, each normalized separately")
    train.add_argument("--test-registration", type=Path,
                       help="one-shot test only: path to the written registration; its SHA-256 is recorded in the run manifest")
    train.add_argument("--resume", action="store_true", help="continue an unfinished run from its last epoch checkpoint (D-040)")
    train.add_argument("--recon-holdout-share", type=float, default=0.0,
                       help="D-042 translation test: share of reconstruction players held out entirely and scored on their windows after training")
    train.add_argument("--exclude-post-first-season-logs", action="store_true",
                       help="strict control (D-041): drop every non-NCAA game dated on/after the player's first NCAA season from "
                            "all input channels, the pool and reconstruction")
    report = sub.add_parser("report-run", help="Fold report for a finished run: paired comparison, calibration, reference rescoring")
    report.add_argument("--run", type=Path, required=True, help="Run directory with run.json, per_unit.csv, tower_state.pt")
    report.add_argument("--compare", type=Path, help="Second run directory on the same fold (e.g. the aggregated baseline)")
    report.add_argument("--tables", type=Path, required=True)
    report.add_argument("--draws", type=int, default=200)
    report.add_argument("--rescore", type=int, default=25, help="units rescored with the SciPy reference: random + largest disagreements")
    report.add_argument("--allow-table-mismatch", action="store_true",
                        help="D-095: report on tables whose digest differs from the run's training tables (recorded in the report)")
    args = parser.parse_args(argv)
    try:
        # Review 2026-11-27 (finding 7): verify-spec and the table builder (which records the specification in the
        # tables' manifest) need the research checkout's pinned files; every other command runs from a public clone or an
        # installed package, with a warning and a record of the skipped verification. Present files are always checked.
        strict = args.command in ("verify-spec", "build-tables")
        spec = verify_specification(args.project, allow_missing=not strict)
        if spec.get("skipped"):
            print(f"fpp: warning: specification verification skipped; missing {', '.join(spec['missing'])} "
                  f"under {Path(args.project).resolve()} (run from the research checkout for full verification)", file=sys.stderr)
        if args.command == "verify-spec":
            result = spec
        elif args.command == "audit-db":
            from .data.source import audit_database
            result = {"specification": spec, "audit": audit_database(args.db)}
            if args.out:
                _write_new(args.out, result)
        elif args.command == "build-tables":
            from .data.assemble import build_tables
            from .data.stores import Stores
            from .data.tables import write_tables
            paths = json.loads(args.stores.read_text()) if args.stores else None
            if args.source == "portal" and paths is not None:
                raise SystemExit("--stores maps legacy store copies; pass --source stores with it (the default source is the portal)")
            if args.source == "portal":
                from .data.portal_stores import PortalStores
                opener = PortalStores(**({"db_dir": args.portal_db} if args.portal_db else {}), dob_rule=args.dob_rule)
            else:
                if args.dob_rule != "provider":
                    raise SystemExit("--dob-rule pre_college needs --source portal (the dated evidence lives there)")
                opener = Stores(paths) if paths else Stores()
            with opener as stores:
                config = {"seasons": [args.first_season, args.last_season], "lag_days": spec_lag(spec, args.project),
                          "specification": spec, "source": args.source, "dob_rule": args.dob_rule,
                          "intl_ratings_refit": bool(args.intl_ratings_refit), "intl_shifts_refit": bool(args.intl_shifts_refit)}
                tables = build_tables(stores, seasons=(args.first_season, args.last_season), lag_days=config["lag_days"],
                                      intl_ratings_refit=bool(args.intl_ratings_refit), intl_shifts_refit=bool(args.intl_shifts_refit))
                payload = write_tables(tables, args.out, config=config, fingerprints=stores.fingerprints())
            result = {"saved": str(args.out), "tables": {k: v["rows"] for k, v in payload["tables"].items()},
                      "audit": payload["audit"]}
        elif args.command == "fold-counts":
            from .data.folds import fold_counts, fold_layout
            from .data.tables import read_tables
            protocol = read_protocol(args.project)
            tables = read_tables(args.tables)
            folds = fold_layout(protocol, first_development=args.first_development)
            test = tables["units"]
            test_players = frozenset(test.loc[(test["season"] == protocol["experiment"]["test_season"]) & test["intl_entrant"], "player_id"])
            frame = fold_counts(tables, folds, test_cohort_players=test_players)
            result = {"kind": "fold_counts", "specification": spec, "tables_manifest_sha256": tables["manifest"].get("tables"),
                      "folds": frame.to_dict(orient="records")}
            _write_new(args.out, result)
            result = {"saved": str(args.out), "folds": frame.to_dict(orient="records")}
        elif args.command == "train":
            from .experiments.train import run_arm
            horizon = None if str(args.recon_horizon_years).lower() == "none" else float(args.recon_horizon_years)
            if horizon is not None:
                if not horizon.is_integer():
                    raise SystemExit("--recon-horizon-years must be a whole number of years or 'none'")
                horizon = int(horizon)             # calendar arithmetic needs an integer year count
            recon_k = tuple(None if part.strip().lower() == "all" else int(part) for part in str(args.recon_k).split(",") if part.strip())
            fy_share = None if str(args.first_year_share).lower() == "natural" else float(args.first_year_share)
            blocks = None if args.feature_blocks is None else tuple(b.strip() for b in str(args.feature_blocks).split(",") if b.strip())
            payload = run_arm(tables=args.tables, fold_season=args.fold, arm=args.arm, seed=args.seed, out=args.out,
                              epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                              nodes_train=args.nodes_train, nodes_eval=args.nodes_eval, max_train_units=args.max_train_units,
                              baseline_rows=args.baseline_rows, model_kind=args.model,
                              exclude_assumed_zeros=args.exclude_assumed_zeros, lambda_plus=args.lambda_plus,
                              pretrain_epochs=args.pretrain_epochs, pretrain_examples=args.pretrain_examples,
                              recon_max_years=horizon, recon_k=recon_k, resume=args.resume,
                              exclude_post_first_season_logs=args.exclude_post_first_season_logs,
                              recon_holdout_share=args.recon_holdout_share,
                              allow_test=args.test_registration is not None and not args.deploy, test_registration=args.test_registration,
                              deploy=args.deploy, label_scope=args.label_scope, weighting=args.weighting, first_year_share=fy_share,
                              feature_schema=args.feature_schema, feature_blocks=blocks, cross_stop=args.cross_stop,
                              cross_stop_folds=args.cross_stop_folds, teacher_caches=args.teacher_cache, distill_alpha=args.distill_alpha, distill_beta=args.distill_beta,
                              width=args.width, hidden=args.hidden, direction_film=args.direction_film, future_weight=args.future_weight,
                              game_dropout=args.game_dropout, average_last=args.average_last,
                              head_hidden=args.head_hidden, attention_pool=args.attention_pool, lr_decay=args.lr_decay, train_overtime_tail=args.train_overtime_tail,
                              row_guard=args.row_guard, history_dropout=args.history_dropout, static_branch=args.static_branch,
                              volume_law=args.shooting_law == "volume", summary_channel=args.summary_channel,
                              history_dropout_scope=args.history_dropout_scope, batch_normalizer=args.batch_normalizer,
                              backward_reader=args.backward_reader, eb_shooting=args.eb_shooting, linked_law=args.linked_season,
                              conditional_law=args.conditional_season, target_clock=args.target_clock)
            result = {"saved": str(args.out), "arm": args.arm, "model": args.model, "fold": args.fold, "seed": args.seed,
                      "counts": payload["counts"], "training": {"epochs_run": payload["training"]["epochs_run"],
                                                                 "best_stop_nll": payload["training"]["best_stop_nll"],
                                                                 "baseline_stop_nll": payload["baseline"]["stop_nll"]},
                      "evaluation": payload["evaluation"], "timing": payload["timing"]}
        elif args.command == "teacher":
            from .experiments.teacher import train_teacher
            horizon = None if str(args.recon_horizon_years).lower() == "none" else int(float(args.recon_horizon_years))
            recon_k = tuple(None if part.strip().lower() == "all" else int(part) for part in str(args.recon_k).split(",") if part.strip())
            blocks = None if args.feature_blocks is None else tuple(b.strip() for b in str(args.feature_blocks).split(",") if b.strip())
            meta = train_teacher(tables=args.tables, fold_season=args.fold, n_splits=args.splits, split=args.split, use_future=args.use_future,
                                 out=args.out, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, nodes_train=args.nodes_train,
                                 threads=args.threads, feature_schema=args.feature_schema, feature_blocks=blocks, row_guard=args.row_guard,
                                 recon_k=recon_k, recon_max_years=horizon, backward_reader=args.backward_reader, width=args.width, hidden=args.hidden,
                                 teacher_lambda=args.teacher_lambda)
            result = {"saved": str(args.out), "fold": args.fold, "split": args.split, "n_splits": args.splits, "use_future": args.use_future,
                      "counts": meta["counts"], "checkpoint_sha256": meta["checkpoint_sha256"], "seconds": meta["seconds"]}
        elif args.command == "report-run":
            from .experiments.report import report_run
            payload = report_run(run=args.run, tables=args.tables, compare=args.compare, draws=args.draws, n_rescore=args.rescore,
                                 allow_table_mismatch=args.allow_table_mismatch)
            result = {"saved": str(args.run / "report.json"), "summary": payload["summary"]}
        elif args.command == "recovery":
            from .experiments.recovery import run_recovery
            result = run_recovery(args.seed, args.n_train, args.n_test, args.schedule, args.nodes,
                                  max_iter=args.max_iter)
            result["specification"] = spec
            _write_new(args.out, result)
            result = {"saved": str(args.out), "kind": result["kind"],
                      "configurations": {k: {"fit": v["fit"], "n_weak": v["n_weak"],
                                             "max_abs_z_identified": v["max_abs_z_identified"],
                                             "excess_nll": v["predictive"]["excess_nll_fitted_minus_true"]}
                                         for k, v in result["configurations"].items()}}
        elif args.command == "gradcheck":
            from .experiments.gradcheck import run_gradcheck
            result = run_gradcheck(args.seed, args.batch_size, args.schedule, args.nodes)
            result["specification"] = spec
            _write_new(args.out, result)
            result = {"saved": str(args.out), "kind": result["kind"],
                      "value_agreement_by_nodes": result["value_agreement_by_nodes"],
                      "gradient_max_rel_err": result["gradient_check"]["max_rel_err"],
                      "timing": result["timing"]}
        else:
            from .experiments.synthetic import run_smoke
            result = run_smoke(args.seed, args.draws, args.score_first, args.schedule)
            result["specification"] = spec
            _write_new(args.out, result)
            result = {"saved": str(args.out), "kind": result["kind"],
                      "draws": args.draws, "scored_draws": args.score_first,
                      "summary": result["summary"]}
        print(json.dumps(to_jsonable(result), indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, ArithmeticError, sqlite3.Error) as exc:
        print(f"fpp: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
