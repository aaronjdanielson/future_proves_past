"""Write README.md from replication/readme/readme_numbers.json, so no number on the page is typed by hand (final model only).

    python3 replication/readme/make_readme_numbers.py
    python3 replication/readme/plot_how_they_play.py && python3 replication/readme/plot_role_and_usage.py && python3 replication/readme/plot_what_travels.py
    python3 replication/readme/write_readme.py
    python3 conference_paper/scripts/supplement_to_readme.py      # the supplementary-material section, before "## People"

The "## People" section (and citation) is carried over unchanged from the current README.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent


def pct(x):
    return f"{100 * x:.0f}"


def main():
    N = json.loads((HERE / "readme_numbers.json").read_text())
    s, m = N["pair"]["Luigi Suigo"], N["pair"]["Miikka Muurinen"]
    r, wf, rc = N["rule"], N["walk_forward"], N["recent"]
    rp = r["Points per 40"]
    hist = N["cohort_history"]
    old = (ROOT / "README.md").read_text()
    people = old[old.index("## People"):]
    season = lambda t: t.replace("--", "–")          # noqa: E731
    body = f"""# Future Proves Past

**Forecasting the first NCAA season of international basketball recruits**

Villanova's Luigi Suigo arrived with {s['input_games']} tracked games, including Italy's Serie A. Arkansas's Miikka Muurinen had {m['input_games']}, including EuroLeague games and EuroBasket 2025. Which freshman would you give the better chance of playing 400 minutes?

Our final model says Muurinen, {pct(m['p400_with'])}% to {pct(s['p400_with'])}%. Training it with the overseas careers of former NCAA players barely moves either number: without those careers it says {pct(m['p400_without'])}% to {pct(s['p400_without'])}%. **What the careers change is how the model expects each of them to play.** Suigo's forecast scoring rate rises from {s['pts40_without']:.1f} to {s['pts40_with']:.1f} points per 40 minutes, and his usage from {s['usg_without']:.1f}% to {s['usg_with']:.1f}%. Muurinen's share of shots taken from three rises from {m['three_share_without']:.0f}% to {m['three_share_with']:.0f}%.

![Suigo and Muurinen: chance of 400 minutes, points per 40, usage, share of shots from three, rebounds and assists per 40, without and with later careers in training. The 400-minute chances move by one to two points; Suigo's scoring rate and usage and Muurinen's three-point share move most.](assets/how_they_play.png)

## Whose role grows when later careers enter?

The {N['named_international']} best-known international arrivals were listed before any forecast was made, and the chart shows every one of them. With later careers in training, the model raises projected usage for **{N['usage_up']}** of them and lowers the chance of 400 minutes for **{N['p400_down']}**. For **{N['less_time_more_usage']}**, both happen: the model is more cautious about how often they will play and expects them to take a larger share of the offense when they do.

![Change in the chance of 400 minutes against change in projected usage for every named international freshman of 2026–27.](assets/role_and_usage.png)

Across all {N['cohort']} freshmen in the issue, the 400-minute chance moves by more than 30 points for {N['down_30pp'] + N['up_30pp']} players: {N['down_30pp']} down and {N['up_30pp']} up. [Paired forecasts for all {N['cohort']}](replication/readme/forecast_changes_2027.csv) · [The {N['named_international']} named recruits](replication/readme/role_and_usage_2027.csv) · [Named-player list](data/forecast_2027_players.csv)

## How much of the model's accuracy fits in a scouting rule?

A staff cannot run a neural network in a film room, so the conference paper distils the model into a rule that can be applied by hand. For each player in a teaching sample, the model forecasts a per-40 rate at a common destination and a 20-minute role, averaged over its five fits. The rule is fitted to those forecasts. It uses the player's league, his rate abroad relative to typical players at his position, and his age. Club players who never came to college can help teach it, because the model supplies the target. The paper gives the rule as Equation 5.2 and the estimator in Appendix D.

Tested forward on {rp['n']} entrant seasons from 2018–19 to 2024–25, reading a scoring rate abroad as the college rate missed by **{rp['raw_rate']:.2f}** points per 40 minutes on average. The model missed by **{rp['model']:.2f}** and the rule by **{rp['taught_rule']:.2f}**, keeping {pct(rp['share_retained'])}% of the model's gain. The rule keeps {pct(r['Rebounds per 40']['share_retained'])}% for rebounds, {pct(r['Assists per 40']['share_retained'])}% for assists and {pct(r['Three-point attempts per 40']['share_retained'])}% for three-point attempts. A second rule, fitted directly to paired careers (Equation 5.1), does as well: {rp['paired_careers_rule']:.2f} for scoring.

![Share of the model's reduction in error that the hand rule keeps, by statistic.](assets/what_travels.png)

[Errors by statistic](replication/readme/rule_forecast_errors.csv)

## How former players help forecast new recruits

For every incoming recruit in our matched-career analysis there are {N['later_career_pairs'] / N['entrant_pairs']:.0f} former college players who made the reverse move. With at least 200 minutes on each side, that is **{N['entrant_pairs']} recruits entering college and {N['later_career_pairs']:,} former college players going overseas**. We know what those former players did in both places.

One network learns two jobs. For past recruits, it reads their pre-college games and predicts the NCAA season that followed. For former college players, it reads their later international games and reconstructs an NCAA season we already know. The two jobs share the model's parameters.

For an incoming recruit, the model reads his earlier games and his destination. It simulates how often he plays, how many minutes he earns, and what he produces in those minutes. That lets a staff ask both "Will he get on the floor?" and "How much will he produce if he does?"

<details>
<summary>See how the same network learns in both directions</summary>

![The training task uses former players' later international games to reconstruct a known NCAA season. At forecast time the same network reads the recruit's pre-college games.](assets/learning_from_later_careers.png)

</details>

## Did the forecasts improve?

In a walk-forward test over {wf['seasons']} seasons, {season(wf['first'])} to {season(wf['last'])}, each season was forecast by models fitted to earlier seasons only. The model trained with later careers gave the seasons {wf['entrant_seasons']:,} entrants actually played **{wf['ratio']:.1f} times the probability** the forward-only version gave them (geometric mean; 95% interval {wf['ratio_lo']:.2f} to {wf['ratio_hi']:.2f}). It did better in {wf['seasons_favoured']} of the {wf['seasons']} seasons, with an interval above zero in {wf['seasons_clear']}.

![The later-career gain season by season, with the direct examples available to training.](assets/fig_walk_forward_gain_gd.png)

It lowered the forecast error (CRPS) on all {wf['statistics']} statistics we score, with intervals excluding zero on {wf['statistics_clear']}, including season minutes ({wf['minutes_pct']:.1f}%) and season points ({wf['points_pct']:.1f}%). Against standard models refitted every season (ridge regression, boosted trees and a Gaussian process), it was ahead of the best of the three in {wf['ahead_of_best_baseline']} of {wf['season_comparisons']} season comparisons. The most recent season, {season(rc['season'])}, shows which part of the gain is robust: the clearest gains were in per-40 rebounds, assists and three-point attempts and in shot mix ({rc['rate_gain_min_pct']:.0f} to {rc['rate_gain_max_pct']:.0f}%), while season minutes and points were level with the forward-only version that year.

<details>
<summary>The gain by statistic, and season by season against the standard models</summary>

![Skill by statistic for international entrants, without and with later careers in training.](assets/fig_skill_gain_gd.png)

![Skill season by season for season minutes and points: the model against the best of three standard models in each season.](assets/fig_walk_forward_gd.png)

</details>

## Forecasts for 2026–27

The final model's forecasts cover every 2026–27 freshman with at least one tracked pre-college game: **{N['cohort']} players**, {N['cohort_international']} of them international. By history: {hist.get('club + national', 0)} club and national team, {hist.get('club only', 0)} club only, {hist.get('national only', 0)} national team only, {hist.get('showcase only', 0)} US showcase only.

The inputs were frozen on 1 October 2026, before the season; no 2026–27 game enters them. The forecasts were issued on 24 November 2026 from five fits of each version and will be scored when the season ends in March 2027. The issues of 10 and 17 November, from earlier configurations, are kept as the record.

<details>
<summary>The conference paper's example: two recruits with the same scoring line abroad</summary>

![Two 2026–27 recruits chosen by a rule fixed in advance, at their own destinations and at five real destination profiles: season minutes and per-40 production.](assets/fig_recruits_2027.png)

</details>

[All {N['cohort']} forecasts](replication/readme/forecasts_2026_27/FORECASTS_2026_27_V21K5L_pooled.md) · [With and without later careers](replication/readme/forecasts_2026_27/FORECASTS_2026_27_V21K5L_pooled_WITH_WITHOUT.md) · [Rates per 40 minutes](replication/readme/forecasts_2026_27/FORECAST_RATES_2026_27_V21K5L_pooled.md) · [Cohort list](data/forecast_2027_cohort.csv)

## Run a season simulation

From a checkout of this repository with Python 3.11 or newer, install the model dependencies. This example draws and scores one synthetic season from the reference distribution.

```sh
python -m pip install -e ".[model]"
python - <<'PY'
from fpp.experiments.synthetic import run_smoke

season = run_smoke(draws=1, score_first=1)["scored_draws"][0]
box = season["outcome"]
print(f"{{box['games']}} games, {{box['starts']}} starts, {{season['points']}} points")
PY
```

[Model code](fpp/model) · [Training and scoring code](fpp/experiments) · [Replication files](replication) · [Supplementary material](#supplementary-material-for-the-conference-paper)

"""
    (ROOT / "README.md").write_text(body + people)
    print(f"README.md written: {len(body.splitlines())} lines before the People section")


if __name__ == "__main__":
    main()
