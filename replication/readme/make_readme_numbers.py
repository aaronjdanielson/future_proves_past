"""Every number on the README that comes from the final model (V22K5L), computed from its saved files, never typed by hand.
(2026-11-30: moved from V21K5L, the November 24 issue, to V22K5L, the November 29 issue and the v22 walk-forward.)

    python3 replication/readme/make_readme_numbers.py      # -> replication/readme/readme_numbers.json and the CSVs below

Inputs (final model only):
  docs/FORECASTS_2026_27_V22K5L_{poi,pooled}.json            bidirectional model, November 29, 2026 issue
  docs/FORECASTS_2026_27_V22K5L_control_{poi,pooled}.json    forward-only version, same issue
  docs/FORECAST_RATES_2026_27_V22K5L_poi.json                per-40 rates and usage, both versions
  conference_paper/data/teacher_rules_validation_matched (all seven seasons).csv   the paper's Table 7 (D-150)
  conference_paper/data/walk_forward_v22/walk_forward.json, walk_forward_skill.csv, walk_forward_per_unit.csv   the paper's walk-forward
Outputs: suigo_muurinen.csv, role_and_usage_2027.csv, forecast_changes_2027.csv, rule_forecast_errors.csv, readme_numbers.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; OUT = Path(__file__).resolve().parent
DOCS, DATA = ROOT / "docs", ROOT / "conference_paper/data"
PAIR = ("Luigi Suigo", "Miikka Muurinen")


def issue(stage: str) -> pd.DataFrame:
    w = pd.DataFrame(json.loads((DOCS / f"FORECASTS_2026_27_V22K5L_{stage}.json").read_text())).set_index("player_id")
    c = pd.DataFrame(json.loads((DOCS / f"FORECASTS_2026_27_V22K5L_control_{stage}.json").read_text())).set_index("player_id")
    assert (w.index == c.index).all(), "the two versions list different players"
    d = w[["name", "team", "group"]].copy()
    d["p400_with"], d["p400_without"] = w.p_rotation_400min, c.p_rotation_400min
    d["minutes_mean_with"], d["minutes_mean_without"] = [m[0] for m in w.minutes], [m[0] for m in c.minutes]
    d["p400_change"] = d.p400_with - d.p400_without
    return d


def main():
    N = {"issue": "final model (V22K5L), November 29, 2026; inputs as of October 1, 2026"}
    poi, pooled = issue("poi"), issue("pooled")
    rates = pd.DataFrame(json.loads((DOCS / "FORECAST_RATES_2026_27_V22K5L_poi.json").read_text())).set_index("player_id")
    poi_in = pd.DataFrame(json.loads((DOCS / "FORECASTS_2026_27_V22K5L_poi.json").read_text())).set_index("player_id")
    # the lead: Suigo and Muurinen
    rows = []
    for name in PAIR:
        p, r = poi[poi.name == name].iloc[0], rates[rates.name == name].iloc[0]
        rows.append({"name": name, "team": p.team, "input_games": int(poi_in.loc[p.name, "input_games"]),
                     "p400_with": p.p400_with, "p400_without": p.p400_without,
                     "pts40_with": r.pts40_with, "pts40_without": r.pts40_without,
                     "usg_with": r.usg_pct_with, "usg_without": r.usg_pct_without,
                     "three_share_with": r.three_rate_with, "three_share_without": r.three_rate_without,
                     "ast40_with": r.ast40_with, "ast40_without": r.ast40_without,
                     "reb40_with": r.orb40_with + r.drb40_with, "reb40_without": r.orb40_without + r.drb40_without})
    sm = pd.DataFrame(rows); sm.to_csv(OUT / "suigo_muurinen.csv", index=False, float_format="%.4f")
    N["pair"] = sm.set_index("name").round(4).to_dict(orient="index")
    # role and usage: every named international recruit (group C of data/forecast_2027_players.csv)
    intl = poi[poi.group == "C"].join(rates[["usg_pct_with", "usg_pct_without"]])
    intl["usg_change"] = intl.usg_pct_with - intl.usg_pct_without
    intl.reset_index().to_csv(OUT / "role_and_usage_2027.csv", index=False, float_format="%.4f")
    N["named_international"] = int(len(intl))
    N["less_time_more_usage"] = int(((intl.p400_change < 0) & (intl.usg_change > 0)).sum())
    N["more_time_less_usage"] = int(((intl.p400_change > 0) & (intl.usg_change < 0)).sum())
    N["usage_up"] = int((intl.usg_change > 0).sum()); N["usage_down"] = int((intl.usg_change < 0).sum()); N["p400_down"] = int((intl.p400_change < 0).sum())
    N["p400_abs_change_median_pp"] = float(100 * intl.p400_change.abs().median())
    N["usg_abs_change_median_pp"] = float(intl.usg_change.abs().median())
    # the cohort
    pooled.reset_index().to_csv(OUT / "forecast_changes_2027.csv", index=False, float_format="%.4f")
    N["cohort"] = int(len(pooled)); N["down_30pp"] = int((pooled.p400_change < -0.30).sum()); N["up_30pp"] = int((pooled.p400_change > 0.30).sum())
    N["cohort_mean_p400_with"], N["cohort_mean_p400_without"] = float(pooled.p400_with.mean()), float(pooled.p400_without.mean())
    # the rule taught by the model (paper Table 7, D-150)
    v = pd.read_csv(DATA / "teacher_rules_validation_matched (all seven seasons).csv").set_index(["statistic", "rule"])
    rr = []
    for st in ("Points per 40", "Rebounds per 40", "Assists per 40", "Three-point attempts per 40"):
        raw, model, taught, paired = (float(v.loc[(st, k), "mae"]) for k in ("raw rate", "teacher target (bidirectional)", "student printed (bidirectional)", "empirical printed"))
        rr.append({"statistic": st, "raw_rate": raw, "model": model, "taught_rule": taught, "paired_careers_rule": paired, "n": int(v.loc[(st, "raw rate"), "n"]),
                   "share_retained": (raw - taught) / (raw - model)})
    rule = pd.DataFrame(rr); rule.to_csv(OUT / "rule_forecast_errors.csv", index=False, float_format="%.4f")
    N["rule"] = rule.set_index("statistic").round(4).to_dict(orient="index")
    # the walk-forward evidence (as in the paper)
    j = json.loads((DATA / "walk_forward_v22/walk_forward.json").read_text())["evaluations"]; ss = sorted(j)
    gains = [j[s]["joint_gain"]["International entrants"] for s in ss]
    pu = pd.read_csv(DATA / "walk_forward_v22/walk_forward_per_unit.csv"); pe = pu[pu.intl_entrant.astype(bool)]
    rng = np.random.default_rng(20261124)
    per = [g.joint_gain.to_numpy(float) for _, g in pe.groupby("season")]
    est = float(np.mean([x.mean() for x in per])); bs = np.mean([x[rng.integers(0, len(x), (2000, len(x)))].mean(1) for x in per], axis=0)
    N["walk_forward"] = {"seasons": len(ss), "first": ss[0], "last": ss[-1], "entrant_seasons": int(len(pe)), "seasons_favoured": sum(g["mean"] > 0 for g in gains),
                         "seasons_clear": sum(g["lo"] > 0 for g in gains), "gain_nats": est, "ratio": float(np.exp(est)),
                         "ratio_lo": float(np.exp(np.quantile(bs, .025))), "ratio_hi": float(np.exp(np.quantile(bs, .975)))}
    sk = pd.read_csv(DATA / "walk_forward_v22/walk_forward_skill.csv"); e = sk[sk.cohort == "International entrants"]
    fo = e[e.forecast == "neural, strict control"].set_index("label")
    rel = 100 * fo.minus_neural / fo.crps
    N["walk_forward"].update({"statistics": int(len(fo)), "statistics_lower": int((fo.minus_neural > 0).sum()), "statistics_clear": int((fo.minus_neural_lo > 0).sum()),
                              "minutes_pct": float(rel["Minutes"]), "points_pct": float(rel["Points"])})
    sc = [c for c in e.columns if c.startswith("skill_")]; ahead = total = 0
    for cohort in ("International entrants", "All first-year"):
        for lab in ("Minutes", "Points"):
            t = sk[(sk.cohort == cohort) & (sk.label == lab)].set_index("forecast")[sc]
            m, best = t.loc["neural"], t.loc[["ridge", "boosted trees", "Gaussian process"]].max()
            ahead += int((m > best).sum()); total += len(sc)
    N["walk_forward"].update({"ahead_of_best_baseline": ahead, "season_comparisons": total})
    # paired careers behind the method (the paper's translation card and rule), the cohort, and the most recent season
    lg = pd.read_csv(DATA / "league_rules_leagues.csv")
    N["entrant_pairs"], N["later_career_pairs"] = int((lg.direction == "direct").sum()), int((lg.direction != "direct").sum())
    co = pd.read_csv(ROOT / "data/forecast_2027_cohort.csv")
    N["cohort_international"] = int((co.group == "C").sum()); N["cohort_history"] = co.history.value_counts().to_dict()
    t = json.loads((DATA / "test_2026_v22/test_results_numbers.json").read_text())
    rates = [r for r in t["clear_rates"] if not r["key"].startswith("p") or r["key"] == "par"]
    N["recent"] = {"season": t["season"], "rate_gain_min_pct": min(r["est"] for r in rates), "rate_gain_max_pct": max(r["est"] for r in rates),
                   "rates": [r["label"] for r in rates], "totals_clear": t["totals_clear"], "n_entrants": t["n_entrants"]}
    (OUT / "readme_numbers.json").write_text(json.dumps(N, indent=1, default=float))
    print(json.dumps(N, indent=1, default=float))
    check_readme(N)


def check_readme(N: dict):
    """2026-11-30: every number in the README's top section (above "Run a season simulation"), asserted against N."""
    r = (ROOT / "README.md").read_text(); top = r[:r.index("## Run a season simulation")]
    S, M = N["pair"]["Luigi Suigo"], N["pair"]["Miikka Muurinen"]; w, ru = N["walk_forward"], N["rule"]
    pc = lambda x: f"{100 * x:.0f}%"      # noqa: E731
    phrases = [
        f"Villanova's Luigi Suigo arrived with {S['input_games']} tracked games", f"Arkansas's Miikka Muurinen had {M['input_games']},",
        f"Our final model says Muurinen, {pc(M['p400_with'])} to {pc(S['p400_with'])}.", f"it says {pc(M['p400_without'])} to {pc(S['p400_without'])},",
        f"raise Muurinen's chance by {round(100 * (M['p400_with'] - M['p400_without']))} points",
        f"rises from {S['pts40_without']:.1f} to {S['pts40_with']:.1f} points per 40", f"usage from {S['usg_without']:.1f}% to {S['usg_with']:.1f}%",
        f"three rises from {M['three_share_without']:.0f}% to {M['three_share_with']:.0f}%", f"rebounding falls from {M['reb40_without']:.1f} to {M['reb40_with']:.1f} per 40",
        f"The {N['named_international']} best-known international arrivals", f"raises projected usage for **{N['usage_up']}**",
        f"lowers the chance of 400 minutes for **{N['p400_down']}**", f"For **{N['less_time_more_usage']}**, both happen",
        f"Across all {N['cohort']} freshmen", f"more than 30 points for {N['down_30pp'] + N['up_30pp']} players: {N['down_30pp']} down and {N['up_30pp']} up",
        f"Tested forward on {ru['Points per 40']['n']} entrant seasons", f"**{ru['Points per 40']['raw_rate']:.2f}** points per 40",
        f"The model's error is **{ru['Points per 40']['model']:.2f}** and the rule's **{ru['Points per 40']['taught_rule']:.2f}**",
        f"keeps {pc(ru['Points per 40']['share_retained'])} of the model's gain", f"It keeps {pc(ru['Rebounds per 40']['share_retained'])} for rebounds, {pc(ru['Assists per 40']['share_retained'])} for assists, and {pc(ru['Three-point attempts per 40']['share_retained'])} for three-point attempts",
        f"{ru['Points per 40']['paired_careers_rule']:.2f} for scoring",
        f"there are {round(N['later_career_pairs'] / N['entrant_pairs'])} former college players", f"**{N['entrant_pairs']} recruits entering college and {N['later_career_pairs']:,} former college players going overseas**",
        f"over {w['seasons']} seasons, {w['first']} to {w['last']}", f"the seasons {w['entrant_seasons']:,} entrants actually played **{w['ratio']:.1f} times the probability**",
        f"95% interval {w['ratio_lo']:.2f} to {w['ratio_hi']:.2f}", f"better in {w['seasons_favoured']} of the {w['seasons']} seasons, with an interval above zero in {w['seasons_clear']}.",
        f"on all {w['statistics']} statistics we score, with intervals excluding zero on {w['statistics_clear']}", f"season minutes ({w['minutes_pct']:.1f}%) and season points ({w['points_pct']:.1f}%)",
        f"in {w['ahead_of_best_baseline']} of {w['season_comparisons']} season comparisons",
        f"({round(N['recent']['rate_gain_min_pct'])} to {round(N['recent']['rate_gain_max_pct'])}%)",
        f"**{N['cohort']} players**, {N['cohort_international']} of them international",
        f"{N['cohort_history']['club + national']} club and national team, {N['cohort_history']['club only']} club only, {N['cohort_history']['national only']} national team only, {N['cohort_history']['showcase only']} US showcase only",
    ]
    assert w["statistics_lower"] == w["statistics"], "the README says the model lowered the error on all statistics"
    assert N["recent"]["totals_clear"] == 0 and "no season total improved clearly" in top, "the README's 2025-26 sentence about season totals"
    assert (M["p400_with"] > S["p400_with"]) and abs(S["p400_with"] - S["p400_without"]) < 0.01, "the README's lead: Muurinen ahead, Suigo unchanged"
    missing = [x for x in phrases if x not in top]
    assert not missing, "README numbers out of date:\n  " + "\n  ".join(missing)
    print(f"README: {len(phrases)} number phrases checked")


if __name__ == "__main__":
    main()
