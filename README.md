# Future Proves Past

**Forecasting the first NCAA season of international basketball recruits**

Villanova's Luigi Suigo arrived with 74 tracked games, including Italy's Serie A. Arkansas's Miikka Muurinen had 41, including EuroLeague games and EuroBasket 2025. Which freshman would you give the better chance of playing 400 minutes?

Our final model says Muurinen, 52% to 44%. Without the overseas careers of former NCAA players in training, it says 43% to 44%, so those careers raise Muurinen's chance by 9 points and leave Suigo's where it was. **They also change how the model expects each of them to play.** Suigo's forecast scoring rate rises from 11.2 to 12.5 points per 40 minutes and his usage from 14.5% to 16.7%. Muurinen's share of shots taken from three rises from 40% to 49%, and his rebounding falls from 9.1 to 8.1 per 40. These are the issued forecasts, on each team's previous schedule. The paper's Figure 7 puts both players on a common 31-game schedule.

![Suigo and Muurinen: chance of 400 minutes, points per 40, usage, share of shots from three, rebounds and assists per 40, without and with later careers in training. Muurinen's 400-minute chance rises by 9 points and Suigo's is unchanged. Suigo's scoring rate and usage and Muurinen's three-point share move most.](assets/how_they_play.png)

## Whose role grows when later careers enter?

The 18 best-known international arrivals were listed before any forecast was made, and the chart shows every one of them. With later careers in training, the model raises projected usage for **15** of them and lowers the chance of 400 minutes for **15**. For **12**, both happen: the model is more cautious about how often they will play and expects them to take a larger share of the offense when they do.

![Change in the chance of 400 minutes against change in projected usage for every named international freshman of 2026–27.](assets/role_and_usage.png)

Across all 282 freshmen in the issue, the 400-minute chance moves by more than 30 points for 16 players: 13 down and 3 up. [Paired forecasts for all 282](replication/readme/forecast_changes_2027.csv) · [The 18 named recruits](replication/readme/role_and_usage_2027.csv) · [Named-player list](data/forecast_2027_players.csv)

## How much of the model's accuracy fits in a scouting rule?

A staff cannot run a neural network in a film room, so the conference paper distils the model into a rule that can be applied by hand. For each player in a teaching sample, the model forecasts a per-40 rate at a common destination and a 20-minute role, averaged over its five fits. The rule is fitted to those forecasts. It uses the player's league, his rate abroad relative to typical players at his position, and his age. Club players who never came to college can help teach it, because the model supplies the target. The rule has the form of the paper's Equation 5.1, and the supplement gives the estimator.

Tested forward on 115 entrant seasons from 2018–19 to 2024–25, reading a scoring rate abroad as the college rate gives a mean absolute error of **4.57** points per 40 minutes. The model's error is **2.38** and the rule's **2.83**, so the rule keeps 79% of the model's gain. It keeps 44% for rebounds, 97% for assists, and 69% for three-point attempts. The same equation fitted directly to paired careers does about as well: 2.78 for scoring.

![Share of the model's reduction in error that the hand rule keeps, by statistic.](assets/what_travels.png)

[Errors by statistic](replication/readme/rule_forecast_errors.csv)

## How former players help forecast new recruits

For every incoming recruit in our matched-career analysis there are 31 former college players who made the reverse move. With at least 200 minutes on each side, that is **183 recruits entering college and 5,731 former college players going overseas**. We know what those former players did in both places.

One network learns two jobs. For past recruits, it reads their pre-college games and predicts the NCAA season that followed. For former college players, it reads their later international games and reconstructs an NCAA season we already know. The two jobs share the model's parameters.

For an incoming recruit, the model reads his earlier games and his destination. It simulates how often he plays, how many minutes he earns, and what he produces in those minutes. That lets a staff ask both "Will he get on the floor?" and "How much will he produce if he does?"

<details>
<summary>See how the same network learns in both directions</summary>

![The training task uses former players' later international games to reconstruct a known NCAA season. At forecast time the same network reads the recruit's pre-college games.](assets/learning_from_later_careers.png)

</details>

## Did the forecasts improve?

In a walk-forward test over 14 seasons, 2012–13 to 2025–26, each season was forecast by models fitted to earlier seasons only. The model trained with later careers gave the seasons 2,039 entrants actually played **1.3 times the probability** the forward-only version gave them (geometric mean; 95% interval 1.25 to 1.46). It did better in 13 of the 14 seasons, with an interval above zero in 8.

![The later-career gain season by season, with the direct examples available to training.](assets/fig_walk_forward_gain_gd.png)

It lowered the forecast error (CRPS) on all 25 statistics we score, with intervals excluding zero on 18, including season minutes (2.1%) and season points (2.8%). Against standard models refitted every season (ridge regression, boosted trees and a Gaussian process), it was ahead of the best of the three in 45 of 56 season comparisons. In the most recent season, 2025–26, the clearest gains were in the share of attempts from three and in per-40 turnovers, field-goal attempts and free-throw attempts (5 to 8%), while no season total improved clearly that year.

<details>
<summary>The gain by statistic, and season by season against the standard models</summary>

![Skill by statistic for international entrants, without and with later careers in training.](assets/fig_skill_gain_gd.png)

![Skill season by season for season minutes and points: the model against the best of three standard models in each season.](assets/fig_walk_forward_gd.png)

</details>

## Forecasts for 2026–27

The final model's forecasts cover every 2026–27 freshman with at least one tracked pre-college game: **282 players**, 220 of them international. By history: 141 club and national team, 47 club only, 69 national team only, 25 US showcase only.

The inputs were frozen on October 1, 2026, before the season; no 2026–27 game enters them. The forecasts were issued on November 29, 2026, from five fits of each version and will be scored when the season ends in March 2027. The earlier issues of November 10, 17, and 24, from earlier configurations, are kept in the repository.

<details>
<summary>The conference paper's Figure 7: four international recruits</summary>

![Production per 40 minutes forecast for Suigo and Muurinen (2026–27) at their programs and for Lukić and Joksimović (2027–28) at a stronger program, with and without later careers in training.](assets/fig_recruits_v22.png)

</details>

[All 282 forecasts](replication/readme/forecasts_2026_27/FORECASTS_2026_27_V22K5L_pooled.md) · [With and without later careers](replication/readme/forecasts_2026_27/FORECASTS_2026_27_V22K5L_pooled_WITH_WITHOUT.md) · [Rates per 40 minutes](replication/readme/forecasts_2026_27/FORECAST_RATES_2026_27_V22K5L_pooled.md) · [Cohort list](data/forecast_2027_cohort.csv)

## Run a season simulation

From a checkout of this repository with Python 3.11 or newer, install the model dependencies. This example draws and scores one synthetic season from the reference distribution.

```sh
python -m pip install -e ".[model]"
python - <<'PY'
from fpp.experiments.synthetic import run_smoke

season = run_smoke(draws=1, score_first=1)["scored_draws"][0]
box = season["outcome"]
print(f"{box['games']} games, {box['starts']} starts, {season['points']} points")
PY
```

[Model code](fpp/model) · [Training and scoring code](fpp/experiments) · [Replication files](replication) · [Supplementary material (PDF)](supplement/Future_Proves_Past_Supplement.pdf)

The supplementary material for the conference paper is in [`supplement/Future_Proves_Past_Supplement.pdf`](supplement/Future_Proves_Past_Supplement.pdf). Its text is also reproduced below.

<!-- BEGIN paper supplement (written by conference_paper/scripts/supplement_to_readme.py; do not edit by hand) -->
## Supplementary material for the conference paper

Material moved out of the paper's appendices, verbatim. References to tables, figures and equations of the paper carry the paper's numbers.

<details>
<summary><b>Inputs at the Forecast Date and Every Fit Used</b></summary>

An audit of the inputs, made for this paper, classified each by what it describes and whether it was available on October 1 of the season forecast (Table 1).

<div id="tab:inputs">

| **Input** | **What it describes** | **Available at the cutoff?** |
|:---|:---|:---|
| The player’s games | Games played before October 1 | Yes, taking a game’s box score to be released the day after the game |
| Opponent and team strength on those games | The final rating of the game’s season | Yes; when that season ends after the cutoff, the prior season’s value or none |
| Destination rating, pace, style, games | The team’s previous season | Yes |
| Destination returning roster | Previous-season production of players on the season’s roster | The statistics, yes; the roster is the final one historically and the preseason one for 2026–27 |
| Schedule length | Games the team played, tournaments and postseason included | No: realized in historical scores, the previous season’s count for 2026–27. A likelihood condition in the neural model; an input of the baselines |
| Eligibility class | The provider’s class label for the season | Not read by the model: redshirt and ineligible labels are assigned in hindsight |
| Conference, role, seasons completed | Membership and earlier roster history | Yes, given the roster |
| Age, size, position, recruiting rank | A current snapshot | Taken as stable; snapshot dates are not recorded |
| Normalization | Training examples through September 30 | Yes |

Inputs and their availability at the forecast cutoff.

</div>

#### Inputs in detail.

Each game row holds the player’s box-score line, whether he started, the score, the strength of both teams, his age, the date, and the competition, country, and age group. Each history channel’s summaries also include contrasts within and between seasons, and a small network combines a channel’s summaries into one description. The player inputs are his age at the forecast date, height, weight, position, completed college seasons, national recruiting rank (filled in when missing), and the kind of league he came from. A player arriving from junior college or a lower division also brings his last season line there, with shooting percentages shrunk toward typical values. The destination inputs are the team’s prior offensive and defensive ratings and pace, its conference, the shares of minutes, points, rebounds, and starts returning from its roster, and a plus-minus rating of its returning players, adjusted for teammates and opponents (RAPM) \[sill2010\]. The timing inputs also carry the player’s age at each game.

#### Baselines with more inputs.

With the neural model’s remaining destination inputs added (prior pace and games, the returning-roster block, and style rates), boosted trees scored 136 for entrant minutes against 131 without them ($`+4.5\ [0.4,8.5]`$) and had the worse score on the validation season in both evaluations, so the main text keeps the original specification.

Table 2 lists every fit used in this paper: the season it scores, its role, the seasons it was trained on, and the season it stopped on.

<div id="tab:chronology">

| **Season scored** | **Role** | **Trained on** | **Early stopping** | **Fits per version** |
|:---|:---|:---|:---|:---|
| –13 to 2024–25 | walk-forward (Section 4 of the paper) | every season up to two before, and four-fifths of the season before | the other fifth of the season before | , mixed |
| –26 | test, the last walk-forward season (Section 4 of the paper) | through 2023–24, and four-fifths of 2024–25 | the other fifth of 2024–25 | , mixed; 5 more with shuffled pairing |
| –27 and 2027–28 | issued forecasts (Section 5 of the paper) | through 2024–25, and four-fifths of 2025–26 | the other fifth of 2025–26 | , mixed |
| –25 | choice of the season law (Section 3 of the paper) | through 2022–23, and half of 2023–24 | the other half of 2023–24 | , four configurations, bidirectional only |

Chronology of the fits. Each of the five fits of a row stops early on a different fifth of the season before the scored season and is trained on the rest, so the scored season is used for neither, and the five are mixed with equal weights. The shuffled-pairing fits are bidirectional only. The destination scenarios (2022–23 and 2023–24), the distilled rules, and the scorecard reuse the walk-forward fits of the seasons they score, and Figure 7 of the paper’s forecasts come from the issued fits. The fits that chose the season law used an earlier data build. The earlier configuration of Appendix “The 2025–26 Test of an Earlier Configuration” has its own fits, described there.

</div>

**The eligibility class.** The provider’s label for a redshirt season is assigned after the fact, mostly to first-year players who did not play. A model that reads it learns an association that is unavailable at a forecast date, so no fit in this paper reads it.

**Cohorts.** A unit is a roster row, so a first season with no appearances is part of the population and is scored through the model’s hurdle. Of the 2,580 entrants, seven had first seasons cancelled in 2020–21, and 185 more lack reliably linked outcomes and are excluded from training and scoring. The remaining 2,388 include 219 with no appearances.

</details>

<details>
<summary><b>Baseline Models and Scoring Rules</b></summary>

**Baselines.** Ridge regression and boosted trees forecast each season total with a hurdle at zero and a Gaussian on the square-root scale for positive outcomes. We fit both to first-year players of the seasons through the training cutoff and tune them once on the following season. Their inputs are age, height, weight, position, schedule length, destination ratings, recruiting rank, prior-league category, and summaries of the pre-college games. The Gaussian process uses the same inputs and the same hurdle form. A probit classifier models whether a player plays at all, and a regression models the square root of positive totals. Both are sparse variational Gaussian processes with a squared-exponential kernel, one length-scale per standardized input, and 256 learned inducing points, fitted by maximizing the evidence lower bound without a grid search. The baselines read fewer destination inputs than the neural model, are trained on first-year seasons only where the neural model’s forward task uses every NCAA player-season through the cutoff, summarize a player’s history where the neural model encodes his games, and have no later-career supervision. Adding the neural model’s remaining destination inputs made them less accurate (Section “Inputs at the Forecast Date and Every Fit Used”). Their specification was fixed before any score was computed.

**Season totals.** Games, minutes, points, rebounds, assists, steals plus blocks, and turnovers are scored as forecast, zeros included, from 1,000 simulated seasons per player; the reference is the pooled distribution among first-year players of the training seasons.

**Rates and percentages.** These are scored among players with at least 100 minutes or 20 attempts, a condition unknown in advance and applied to every forecast. For the neural model the rate is computed within each of its simulated seasons, using the draws in which the player reaches the same threshold, so the forecast carries its uncertainty about playing time. Ridge regression, boosted trees, and the Gaussian process forecast the rate directly, the Gaussian process with a normal predictive distribution truncated to the rate’s range. The reference is the pooled distribution of the rate among training-season first-year players above the threshold.

</details>

<details>
<summary><b>Further Diagnostics of Shooting</b></summary>

**The college three-point line.** In the outcomes alone, entrants shot $`1.2\ [0.6,1.8]`$ points above other first-year players from 2010–11 to 2018–19, when the college line (20 ft 9 in) was shorter than the international line (6.75 m), and $`0.6\ [0.0,1.2]`$ below them from 2019–20, when the college line moved to that distance; the change is $`1.8\ [0.9,2.6]`$ points. This is consistent with a changing translation relationship and cannot distinguish the line change from changes in recruiting composition or roles.

**A volume-aware shooting law.** Because makes are generated after attempts, the law of makes given attempts may depend on the attempts. We let the make probability move on the logit scale by $`\gamma_h[\log(1+A)-c_h]`$ for shot type $`h`$, kept the concentration, and estimated the three $`\gamma_h`$ with the network in both versions, on the same folds and seeds as the two-seed ensembles. The estimates were the same in all eight fits: about 0.09 for twos, 0.20 for threes and 0.18 for free throws. Three-point skill for entrants rose from $`-0.04`$ to 0.00, and the joint log score of all first-year players by $`0.075\ [0.055,0.096]`$. But with attempts simulated, season makes were not better: the CRPS of three-pointers made changed by $`+0.03\ [-0.13,0.18]`$ for entrants and by $`+0.05\ [0.02,0.08]`$ for all first-year players, and for entrants the comparison was not decisive either way. The criterion fixed before the fits required all three conditions, so the revision was not adopted.

**An empirical-Bayes shooting summary.** We also tested an empirical-Bayes summary of each history channel’s makes and attempts, a sufficient-statistic form of the Rao–Blackwellized shooting percentages of \[dalygrafstein2019\]. Added to an earlier configuration it lowered the 2025–26 CRPS of three-point percentage by 2.0% for all first-year players and 3.9% for entrants, both intervals excluding zero. It summarizes only players with tracked games. On top of the final model it did not improve first-year players as a whole on the 2024–25 validation season ($`-0.5\%`$), so the rule fixed in advance did not adopt it; for the 69 players there with tracked games its estimated gain was positive but not distinguishable from zero ($`+0.8\%`$).

</details>

<details>
<summary><b>A Scorecard Distilled from the Model’s Playing-Time Forecasts</b></summary>

Can the forecast be written as a rule a coaching staff could apply by hand? We taught a twelve-input scorecard to reproduce the model’s expected minutes, a form of distillation \[hinton2015\]. Its inputs are age, position, club experience and league strength, national-team games, recency, the destination’s prior rating and returning minutes, and whether the player has a national recruiting rank. The teacher is the final model’s walk-forward forecast, each season forecast from earlier seasons only. The scorecard was taught on the model’s forecasts for the 200 entrants of 2021–22 and 2022–23 and scored on the 137 entrants of 2023–24.

Let $`\bar m_i=\mathbb E_{p_{\text{forecast}}}[M_i\mid X_i,S_i]`$ be the model’s expected season minutes for entrant $`i`$, the mean of its simulated seasons, and let $`\boldsymbol z_i\in\{0,1\}^{q}`$ code the levels of the twelve inputs, with one base level per input dropped ($`q=28`$). The scorecard is $`\hat m(\boldsymbol z)=\hat w_0+\hat{\boldsymbol w}^\top\boldsymbol z`$, with
``` math
(\hat w_0,\hat{\boldsymbol w})=\arg\min_{w_0,\boldsymbol w}\ \sum_{i\in\mathcal D}\bigl(\bar m_i-w_0-\boldsymbol w^\top\boldsymbol z_i\bigr)^2+\alpha\lVert\boldsymbol w\rVert_2^2,
```
where $`\mathcal D`$ is the teaching set and $`\alpha`$ is chosen by cross-validation within it. The student learns the teacher’s forecast rather than the realized seasons; fitted to realized minutes instead, the same rule replaces $`\bar m_i`$ by $`m_i`$. We measure fidelity as the correlation between $`\hat m(\boldsymbol z_i)`$ and $`\bar m_i`$ on a season outside $`\mathcal D`$, and accuracy as the error of $`\hat m(\boldsymbol z_i)`$ against realized minutes.

As a predictor the scorecard is useful. Its root mean squared error for season minutes was 236, against 215 for the full model and 279 for the mean of earlier entrants. The same scorecard fitted to those 200 players’ realized minutes scored 246, a point estimate that favours teaching it with the model’s forecasts, though the paired difference was uncertain. Fitted to the realized seasons of all 1,793 earlier entrants it scored 237. The taught scorecard achieved a similar point estimate to one fitted to a substantially larger historical sample, and their difference was uncertain. As an explanation of the model the scorecard is imperfect. On seasons it was not taught on, its expected minutes correlate 0.66 with the model’s and differ from them by 95 minutes on average, and six of its 28 entries change sign from one teaching set to another.

**Fidelity.** Taught on the model’s forecasts for the entrants of three seasons and compared with its forecasts for the fourth, its correlation with the model’s expected minutes was 0.73, 0.72, 0.66, and 0.60 (pooled $`0.66\ [0.62,0.71]`$); a depth-three tree reached 0.48 and boosted trees on the same inputs 0.67. Table 3 gives the scorecard.

<div id="tab:scorecard">

| **Input** | **Base level** | **Other levels: minutes added (range across four teaching sets)** |
|:---|:---|:---|
| Recruiting rank | unranked | ranked $`+166`$ ($`+155`$ to $`+181`$) |
| Returning minutes | –60% | over 60% $`-67`$ ($`-86`$ to $`-43`$); under 35% $`+81`$ ($`+75`$ to $`+83`$); unknown $`-20`$ ($`-23`$ to $`-12`$) |
| Position | forward | center $`-49`$ ($`-53`$ to $`-35`$); guard $`+40`$ ($`+31`$ to $`+53`$); unknown $`+50`$ ($`+44`$ to $`+57`$) |
| Age | –21 | over 21 $`+76`$ ($`+65`$ to $`+79`$); under 19.5 $`-9`$ ($`-12`$ to $`+3`$)$`^\dagger`$; unknown $`-6`$ ($`-44`$ to $`+1`$)$`^\dagger`$ |
| League strength | $`-`$<!-- -->4.75 to $`-`$<!-- -->3 | below $`-`$<!-- -->4.75 $`-13`$ ($`-17`$ to $`-2`$); unknown $`+8`$ ($`+3`$ to $`+13`$); $`-`$<!-- -->3 or above $`+54`$ ($`+35`$ to $`+58`$) |
| Last game | within 200 days | longer ago $`-65`$ ($`-66`$ to $`-59`$) |
| Destination net rating | –10 | above 10 $`-33`$ ($`-37`$ to $`-20`$); below 0 $`+30`$ ($`+24`$ to $`+44`$); unknown $`-20`$ ($`-23`$ to $`-12`$) |
| Club points per 40 | –17 | over 17 $`+31`$ ($`+18`$ to $`+69`$); under 100 club minutes $`-5`$ ($`-11`$ to $`+32`$)$`^\dagger`$; under 12 $`-18`$ ($`-22`$ to $`+12`$)$`^\dagger`$ |
| Club minutes per game | –22 | over 22 $`+18`$ ($`+12`$ to $`+24`$); under 12 $`-29`$ ($`-43`$ to $`-23`$) |
| National team | none | any game $`+31`$ ($`+27`$ to $`+36`$) |
| Club games | –29 | or more $`+28`$ ($`+0`$ to $`+34`$)$`^\dagger`$ |
| Competition | mostly senior | mostly youth $`+12`$ ($`-1`$ to $`+17`$)$`^\dagger`$ |

The scorecard taught on the model’s forecasts for 631 entrants of four seasons: expected season minutes are 241 at the base levels plus the entries that apply. League strength is on the scale of the tables’ cross-league rating. A dagger marks an entry whose sign changes across teaching sets. A player with no club games receives a further 57 minutes through three inputs that share that level.

</div>

</details>

<details>
<summary><b>Destination Profiles</b></summary>

For each scored season the fifteen profiles are the three real teams nearest, in standardized distance, to each of five targets: prior net rating at its 85th or 15th percentile crossed with returning minutes share at its 80th or 20th, and both medians. A scenario replaces every destination input and the conference with that team’s. All 20 fitted models (five per version and season) reproduced their saved forecasts for the whole season exactly before any scenario was run. Expected minutes come from 200 simulated seasons per fit with common random numbers; Monte Carlo standard errors of the contrasts are below one minute. By season, the weaker-minus-stronger contrast is $`134\ [127,142]`$ with later careers and $`100\ [94,105]`$ without in 2022–23, and $`143\ [136,150]`$ with later careers and $`125\ [118,132]`$ without in 2023–24; the few-minus-many returning contrast is $`61\ [58,65]`$ with later careers and $`70\ [66,74]`$ without in 2022–23, and $`76\ [72,80]`$ with later careers and $`77\ [72,81]`$ without in 2023–24. The criterion fixed in advance for saying that later-career training changes a contrast was an interval for the difference that excludes zero in the two-season average together with the same sign in both seasons and in every fit; it was met for weaker profiles minus stronger.

<figure id="fig:destination" data-latex-placement="!htbp">
<img src="assets/paper/fig_destination.png" />
<figcaption>The same entrants at different destinations. Mean expected season minutes of each season’s international entrants when the complete profile of a real team is supplied as the destination: three teams near each of five targets defined by prior net rating (stronger or weaker) and the share of minutes returning (many or few back). Large markers are category means and small dots single teams. Each version of the model is the equal mixture of five fits, with 200 simulated seasons per fit.</figcaption>
</figure>

</details>

<details>
<summary><b>League Factors and Paired Careers in Both Directions</b></summary>

**The translation card in both directions.** What does a line abroad become in college? Table 4 answers from paired careers in both directions: 183 entrants with at least 200 minutes in club or youth games before college and 200 in their first NCAA season, and 5,731 former NCAA players with at least 200 minutes in their last college season and in their first season abroad. The factor is the players’ mean NCAA rate divided by their mean international rate. The slope says how much of a difference between two players’ international rates appears in their NCAA rates.

<div id="tab:card">

<table>
<caption>A translation card from paired careers, NCAA seasons 2011–12 to 2024–25. Entrants: pre-college club or youth games against the first NCAA season. Later careers: the last NCAA season against the first season abroad. League tiers use the tables’ cross-league strength rating. Shot usage is the player’s field-goal attempts divided by his team’s attempts during his minutes; for the shares and percentages the factor is the ratio of the players’ mean values. Intervals are 95%, from resampling players. The card describes players who made each move; later careers are older players under different selection [calvo2026].</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: center;"><strong>Factor: NCAA rate <span class="math inline">÷</span> international rate</strong></td>
<td colspan="2" style="text-align: center;"><strong>Slope</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Statistic</strong></td>
<td style="text-align: right;">entrants</td>
<td style="text-align: right;">later careers</td>
<td style="text-align: right;">entrants</td>
<td style="text-align: right;">later careers</td>
</tr>
<tr>
<td style="text-align: left;">Points per 40</td>
<td style="text-align: right;"><span class="math inline">0.76 [0.72, 0.79]</span></td>
<td style="text-align: right;"><span class="math inline">0.84 [0.84, 0.85]</span></td>
<td style="text-align: right;"><span class="math inline">0.35</span></td>
<td style="text-align: right;"><span class="math inline">0.32</span></td>
</tr>
<tr>
<td style="text-align: left;">strongest senior leagues</td>
<td style="text-align: right;"><span class="math inline">0.89 [0.74, 1.07]</span></td>
<td style="text-align: right;"><span class="math inline">0.98 [0.96, 1.00]</span></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">middle senior leagues</td>
<td style="text-align: right;"><span class="math inline">0.75 [0.69, 0.83]</span></td>
<td style="text-align: right;"><span class="math inline">0.88 [0.86, 0.89]</span></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">weaker senior leagues</td>
<td style="text-align: right;"><span class="math inline">0.76 [0.70, 0.82]</span></td>
<td style="text-align: right;"><span class="math inline">0.78 [0.78, 0.79]</span></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">senior leagues of unknown strength</td>
<td style="text-align: right;"><span class="math inline">0.77 [0.63, 0.91]</span></td>
<td style="text-align: right;"><span class="math inline">0.77 [0.75, 0.80]</span></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">youth competitions</td>
<td style="text-align: right;"><span class="math inline">0.71 [0.65, 0.77]</span></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">Rebounds per 40</td>
<td style="text-align: right;"><span class="math inline">0.95 [0.91, 0.98]</span></td>
<td style="text-align: right;"><span class="math inline">0.92 [0.92, 0.93]</span></td>
<td style="text-align: right;"><span class="math inline">0.76</span></td>
<td style="text-align: right;"><span class="math inline">0.73</span></td>
</tr>
<tr>
<td style="text-align: left;">Assists per 40</td>
<td style="text-align: right;"><span class="math inline">0.85 [0.80, 0.90]</span></td>
<td style="text-align: right;"><span class="math inline">0.86 [0.85, 0.87]</span></td>
<td style="text-align: right;"><span class="math inline">0.60</span></td>
<td style="text-align: right;"><span class="math inline">0.62</span></td>
</tr>
<tr>
<td style="text-align: left;">Three-point attempts per 40</td>
<td style="text-align: right;"><span class="math inline">0.83 [0.78, 0.89]</span></td>
<td style="text-align: right;"><span class="math inline">0.86 [0.85, 0.86]</span></td>
<td style="text-align: right;"><span class="math inline">0.76</span></td>
<td style="text-align: right;"><span class="math inline">0.79</span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">Shot usage: share of team attempts while on the floor</td>
<td style="text-align: right;"><span class="math inline">0.83 [0.79, 0.86]</span></td>
<td style="text-align: right;"><span class="math inline">0.95 [0.95, 0.96]</span></td>
<td style="text-align: right;"><span class="math inline">0.32</span></td>
<td style="text-align: right;"><span class="math inline">0.49</span></td>
</tr>
<tr>
<td style="text-align: left;">Share of attempts taken from three</td>
<td style="text-align: right;"><span class="math inline">1.16 [1.09, 1.22]</span></td>
<td style="text-align: right;"><span class="math inline">1.03 [1.01, 1.04]</span></td>
<td style="text-align: right;"><span class="math inline">1.11</span></td>
<td style="text-align: right;"><span class="math inline">0.98</span></td>
</tr>
<tr>
<td style="text-align: left;">Two-point %</td>
<td style="text-align: right;"><span class="math inline">1.00 [0.97, 1.03]</span></td>
<td style="text-align: right;"><span class="math inline">0.96 [0.96, 0.96]</span></td>
<td style="text-align: right;"><span class="math inline">0.39</span></td>
<td style="text-align: right;"><span class="math inline">0.45</span></td>
</tr>
<tr>
<td style="text-align: left;">Three-point %</td>
<td style="text-align: right;"><span class="math inline">1.05 [1.00, 1.10]</span></td>
<td style="text-align: right;"><span class="math inline">1.02 [1.01, 1.02]</span></td>
<td style="text-align: right;"><span class="math inline">0.27</span></td>
<td style="text-align: right;"><span class="math inline">0.20</span></td>
</tr>
</tbody>
</table>

</div>

Five rules of thumb follow. A scoring rate shrinks: entrants scored at about three quarters of their international rate, nine tenths from the strongest senior leagues, about three quarters from middle and weaker leagues, and seven tenths from youth competitions. Only a third of the gap between two players’ scoring rates carried over. Rebounding carried over almost intact. Playmaking and three-point volume each lost about a sixth, and most of a difference between two players survived. Shooting percentages did not shift systematically.

A player’s shooting volume and makes follow from three parts of his shot profile, and they translate differently. Usage, the share of his team’s attempts he takes while on the floor, fell by a sixth and was the least stable part: an entrant kept only a third of his distance from the average. Shot mix was the most portable. Entrants took a larger share of their attempts from three in college than abroad, by about a sixth, and a difference between two players’ mixes carried over in full. Accuracy kept its level on twos and threes alike, but individual differences did not last: two fifths of a gap on twos and about a quarter on threes.

The two directions tell nearly the same story for rebounds, assists, and three-point volume, with about thirty times as many pairs in the later-career direction. For scoring, the later-career factors are about a tenth higher in the strongest and middle tiers, as one would expect when the comparison is with older players, and nearly level in the weaker tier; in both directions the strongest leagues keep the most.

#### Constants of the rule.

Table 5 gives the constants needed to apply the translation rule of Section 5.2 of the paper (Equation 5.1 of the paper) by hand.

<div id="tab:ruleconstants">

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
|  | **Typical rate $`m`$** | **Carry-over** | **Position $`G`$** | **Age $`A`$** |
| **Per 40 minutes** | guard / wing / big | $`s`$ | guard / wing / big | under 19.5 / to 20.5 / older |
| Points | 15.7 / 15.2 / 14.3 | 0.65 | 0.93 / 0.98 / 1.09 | 1.00 / 0.96 / 1.05 |
| Rebounds | 5.0 / 7.3 / 9.6 | 0.67 | 0.99 / 1.01 / 1.00 | 1.01 / 0.99 / 0.99 |
| Threes attempted | 5.8 / 5.0 / 1.9 | 0.87 | — | — |
| Assists | 2.6 (every position) | 0.77 | — | — |

Constants of the translation rule (Equation 5.1 of the paper), from 183 entrants with at least 200 minutes abroad and 200 in their first NCAA season, NCAA seasons 2011–12 to 2024–25. Guards: 68 entrants; wings: 53; bigs: 62. Age is on November 1 of the entry season (75, 63, and 44 entrants). A dash marks a term that did not pass the forward check and is left out.

</div>

#### The rule for three-point percentage.

A percentage on few attempts is mostly noise, so the rule first shrinks his percentage toward the entrants’ average of 32%, as if the player had taken 100 more attempts at that rate. NBA shooting points the same way: half a season’s raw three-point percentage predicts the rest of the season worse than the league average, and averaging each shot’s modelled make probability from ball tracking, a Rao–Blackwell estimator, then shrinking toward a prior worth ten league-average attempts improves the forecast \[dalygrafstein2019\]. Then
``` math
\text{NCAA 3P\%} \;\approx\; 33.1\% + 0.45 \times (\text{shrunk 3P\%} - 32.0\%).
```
If the guard of Section 5.2 of the paper has made 38% of 120 threes, his percentage shrinks to 35.3% and translates to 34.6%, or about 1.8 made threes per 40 minutes. The carry-over of 0.45 $`[0.01,0.92]`$ comes from 99 entrants with at least 30 NCAA attempts; 4,180 later careers give 0.44 $`[0.38,0.49]`$.

#### The rule distilled from the model.

For walk-forward season $`v`$ the teacher is the five fits trained on seasons through $`v-1`$, and the transfer set $`\mathcal T`$ holds the entrants of earlier seasons, each forecast as of his own cutoff by fits that were trained on his NCAA season (so the teacher’s values for them are in-sample), and up to 5,000 international club or youth players with no NCAA season up to $`v`$, aged 17.5 to 22.5 at the season-$`v`$ cutoff, with at least 200 minutes in the two preceding years. Each non-entrant enters the model as a club-route freshman without a recruiting rank, and his rate abroad $`x_j`$, league, and strength tier are computed as for entrants. The teacher’s value for player $`j`$ is
``` math
\hat r_j=\frac{1}{15}\sum_{k=1}^{5}\sum_{p=1}^{3}\rho_{jkp},
```
where $`\rho_{jkp}`$ is the expected per-40 rate under fit $`k`$ with the destination replaced by middle profile $`p`$, at a minutes share of one half over 31 games; for points, $`\rho=2\lambda_{\mathrm{A2}}q_{2}+3\lambda_{\mathrm{A3}}q_{3}+\lambda_{\mathrm{Af}}q_{\mathrm{f}}`$, with $`\lambda`$ the attempt rates and $`q`$ the means of the makes laws. The student, Equation (5.1) of the paper with its constants re-estimated, is fitted to $`\hat r_j`$ by weighted least squares in stages, each with a closed-form minimizer:
``` math
\begin{align}
\phi_\ell&=\log\,\arg\min_{F}\sum_{j:\,\ell(j)=\ell}\frac{(\hat r_j-F x_j)^2}{x_j}=\log\frac{\sum_{j:\,\ell(j)=\ell}\hat r_j}{\sum_{j:\,\ell(j)=\ell}x_j},\\
\log F_\ell&=\phi_{t(\ell)}+\frac{\tau^2}{\tau^2+v_\ell}\bigl(\phi_\ell-\phi_{t(\ell)}\bigr),\\
\hat s&=\arg\min_{0\le s\le 1.2}\ \sum_{j\in\mathcal T}\Bigl(\frac{\hat r_j}{F_{\ell(j)}}-m_{g(j)}-s\,\bigl(x_j-m_{g(j)}\bigr)\Bigr)^2,\\
\log G_g&=\frac{n_g}{n_g+20}\,\log\,\arg\min_{G}\sum_{j:\,g(j)=g}\frac{(\hat r_j-G\,b_j)^2}{b_j},\qquad b_j=F_{\ell(j)}\bigl[m_{g(j)}+\hat s\,\bigl(x_j-m_{g(j)}\bigr)\bigr],\end{align}
```
and $`A_a`$ follows Equation (F.6) with $`b_jG_{g(j)}`$ in place of $`b_j`$. Here $`\ell(j)`$, $`g(j)`$, and $`a(j)`$ are player $`j`$’s league, position group, and age band, $`t(\ell)`$ is the league’s strength tier, $`\phi_{t}`$ is the same log ratio over the tier, $`m_g`$ is the mean rate abroad of the position group’s transfer players, $`n_g`$ is their number, $`v_\ell`$ is the delta-method variance of $`\phi_\ell`$, and $`\tau^2`$ is the method-of-moments variance of the leagues’ log factors around their tiers. Factors are estimated for leagues with at least ten transfer players; other leagues take their tier’s. A league $`\times`$ position $`\times`$ age cell with at least 30 transfer players receives a multiplier fitted as in Equation (F.6).

The student is fitted on the entrants and 80% of the non-entrants, and the other 20% measure its agreement with the model out of sample. Most non-entrants have no recorded position; they inform league factors and the carry-over share, and the position and age terms only where a position is known. On held-out non-entrants the distilled rule’s rates correlate 0.79 with the model’s for points, 0.90 for rebounds, 0.85 for assists, and 0.91 for three-point attempts. The distilled rule has a league factor for 35 leagues, against 56 with an entrant pair. Only 2 league $`\times`$ position $`\times`$ age cells reached 30 teaching players, none of them without an entrant pair, and the Liga ACB guard under 19.5 had 0: with positions missing for most non-entrants, cell-specific rules are not yet estimable this way.

#### The rule in detail.

Figure 2 draws the simplest version of Equation 5.1 of the paper, one factor for every entrant, on the entrants themselves.

<figure id="fig:rule" data-latex-placement="!htbp">
<img src="assets/paper/fig_rule.png" />
<figcaption>The translation rule on the entrants themselves. Each dot is one of the 183 entrants: his rate per 40 minutes abroad before college against his rate in his first college season. The dashed line marks equal rates. The solid line is the rule with one factor for all entrants, printed above each panel. A flatter line means that less of a player’s distance from typical carries over: least for points, most for three-point attempts.</figcaption>
</figure>

Each number comes from the data that can support it. League factors come from the 5,731 later careers: a league’s factor is shrunk toward that of clubs of similar strength, multiplied by an offset that aligns later careers with entrants (0.97 for points), and updated with the league’s own entrants where it has any. The carry-over share and the position and age terms come from the 183 entrants of all leagues. A term is printed only if rules that contain it, built from pairs completed before each season from 2018–19 to 2024–25, were at least as accurate for that season’s entrants as one factor applied to every entrant. League, position, and age terms passed for points and rebounds, league and position for three-point attempts, and the league term alone for assists. Table 5 gives the constants. Figure 3 ranks every league for points, and Table 6 lists the factor $`F`$ for every league with at least 40 later-career pairs or 12 entrant pairs; a league is the competition in which the player logged the most minutes on the international side of the pair.

<figure id="fig:leagues" data-latex-placement="!htbp">
<img src="assets/paper/fig_leagues.png" />
<figcaption>What a point abroad is worth in college: the league factor <span class="math inline"><em>F</em></span> for points per 40 minutes in each of the 57 leagues with enough pairs, with 95% intervals. Purple: the factor rests on players who left college for the league. Green: it is also updated with three or more of the league’s own entrants. At 1.0, a point per 40 minutes abroad counts as a point in college before the carry-over adjustment of Equation 5.1 of the paper.</figcaption>
</figure>

#### What the league, position, and age terms add.

One factor for all entrants already brings the scoring error to 2.82; the league, position, and age terms take it to 2.78, a further step of 0.04 that 115 entrant seasons cannot separate from zero (95% interval from 0.27 lower to 0.19 higher). The league factors themselves are estimated precisely, because 5,731 later careers stand behind them, and they hold up on players they were not fitted to: across 2,883 later-career pairs of 2018–19 to 2024–25, a league’s own factor described the players as well as the factor of its strength tier for points and three-point attempts, and better for rebounds (by 0.05 per 40 minutes $`[0.03,0.07]`$) and assists (by 0.013 $`[0.001,0.026]`$). A coaching staff knows a player’s league and does not have a cross-league strength rating; the league’s name serves as well. With every entrant of a league held out, the rule built on its later careers (3.0 points per 40 minutes) did about as well as the factor of the league’s strength tier (3.0) and one factor pooled over all entrants (2.8); neither difference is distinguishable from zero (115 entrants). With one earlier entrant, the difference for assists (0.59 against 0.85) was not distinguishable from zero.

#### Scope.

A factor for a league of strong clubs rests mainly on players who left college for that league (76 for the Liga ACB, and 1 entrant from it). They are older, and their roles abroad shape the factor: it is 0.75 for China’s CBA, where these players averaged 26 points per 40 minutes. The position and age terms are shared by all leagues. Rules fitted to one cell alone, such as ACB guards under 20, are the natural next step, using the model’s forecasts for the club games of players who never entered.

<div id="tab:leagueall">

| **League** | later | entrants | points | rebounds | assists | three-point attempts |
|:---|---:|---:|:--:|:--:|:--:|:--:|
| **League** | later | entrants | points | rebounds | assists | three-point attempts |
| German Pro A | 205 | 3 | $`0.83\ [0.79,0.88]`$ | $`1.03\ [0.98,1.08]`$ | $`0.92\ [0.86,0.98]`$ | $`0.83\ [0.77,0.90]`$ |
| Finnish Korisliiga | 175 | 1 | $`0.75\ [0.71,0.80]`$ | $`0.90\ [0.86,0.95]`$ | $`0.86\ [0.80,0.93]`$ | $`0.78\ [0.72,0.85]`$ |
| British BBL | 172 | 2 | $`0.79\ [0.75,0.84]`$ | $`0.94\ [0.90,0.99]`$ | $`0.79\ [0.73,0.85]`$ | $`0.85\ [0.79,0.93]`$ |
| German BBL | 168 | 3 | $`0.98\ [0.93,1.05]`$ | $`1.15\ [1.10,1.21]`$ | $`1.08\ [1.00,1.17]`$ | $`0.86\ [0.79,0.94]`$ |
| Spanish Segunda FEB | 158 | 10 | $`0.80\ [0.75,0.85]`$ | $`1.03\ [0.99,1.09]`$ | $`1.06\ [0.98,1.17]`$ | $`0.81\ [0.73,0.88]`$ |
| Cypriot Division A | 158 | 0 | $`0.81\ [0.77,0.87]`$ | $`0.89\ [0.85,0.94]`$ | $`0.84\ [0.79,0.91]`$ | $`0.84\ [0.78,0.93]`$ |
| Slovakian Extraliga | 144 | 1 | $`0.77\ [0.72,0.82]`$ | $`0.96\ [0.91,1.01]`$ | $`0.90\ [0.84,0.97]`$ | $`0.84\ [0.76,0.92]`$ |
| Danish Basketligaen | 134 | 5 | $`0.69\ [0.65,0.74]`$ | $`0.89\ [0.85,0.94]`$ | $`0.81\ [0.74,0.87]`$ | $`0.74\ [0.67,0.81]`$ |
| Portuguese LPB | 133 | 1 | $`0.77\ [0.72,0.82]`$ | $`1.00\ [0.96,1.06]`$ | $`0.84\ [0.77,0.91]`$ | $`0.83\ [0.75,0.91]`$ |
| Georgian Super Liga | 130 | 0 | $`0.77\ [0.72,0.82]`$ | $`0.82\ [0.77,0.86]`$ | $`0.76\ [0.70,0.82]`$ | $`0.87\ [0.80,0.96]`$ |
| Mexican CIBACOPA | 129 | 0 | $`0.77\ [0.72,0.83]`$ | $`0.97\ [0.92,1.02]`$ | $`0.84\ [0.77,0.92]`$ | $`0.82\ [0.74,0.90]`$ |
| Spanish Primera FEB | 123 | 2 | $`0.95\ [0.89,1.01]`$ | $`1.11\ [1.05,1.17]`$ | $`1.28\ [1.18,1.43]`$ | $`0.91\ [0.84,1.00]`$ |
| Czech NBL | 121 | 4 | $`0.76\ [0.71,0.81]`$ | $`0.89\ [0.84,0.94]`$ | $`0.83\ [0.77,0.89]`$ | $`0.86\ [0.79,0.95]`$ |
| BNXT League | 115 | 0 | $`0.78\ [0.73,0.84]`$ | $`1.00\ [0.95,1.06]`$ | $`0.90\ [0.83,0.99]`$ | $`0.82\ [0.75,0.90]`$ |
| Australian NBL | 111 | 0 | $`0.93\ [0.87,0.99]`$ | $`0.99\ [0.93,1.04]`$ | $`1.06\ [0.98,1.16]`$ | $`0.90\ [0.83,0.99]`$ |
| Hungarian NBIA | 110 | 1 | $`0.85\ [0.79,0.91]`$ | $`1.02\ [0.97,1.08]`$ | $`0.99\ [0.91,1.07]`$ | $`0.86\ [0.80,0.96]`$ |
| Italian Lega Basket Serie A | 108 | 2 | $`1.05\ [0.99,1.12]`$ | $`1.09\ [1.04,1.16]`$ | $`1.18\ [1.08,1.31]`$ | $`0.92\ [0.85,1.01]`$ |
| Greek HEBA A1 | 108 | 0 | $`1.01\ [0.95,1.08]`$ | $`1.04\ [0.99,1.11]`$ | $`1.12\ [1.03,1.23]`$ | $`0.98\ [0.91,1.09]`$ |
| Swedish Basketligan | 107 | 4 | $`0.75\ [0.71,0.81]`$ | $`0.93\ [0.88,0.98]`$ | $`0.82\ [0.75,0.89]`$ | $`0.87\ [0.80,0.96]`$ |
| German Pro B | 105 | 9 | $`0.67\ [0.63,0.71]`$ | $`0.90\ [0.85,0.95]`$ | $`0.73\ [0.67,0.79]`$ | $`0.74\ [0.67,0.81]`$ |
| Swiss LNA | 105 | 0 | $`0.77\ [0.72,0.82]`$ | $`1.00\ [0.94,1.06]`$ | $`0.86\ [0.79,0.95]`$ | $`0.80\ [0.71,0.88]`$ |
| Polish OBL | 104 | 1 | $`0.84\ [0.78,0.89]`$ | $`0.98\ [0.92,1.05]`$ | $`0.93\ [0.85,1.01]`$ | $`0.89\ [0.81,0.98]`$ |
| Canadian NBL | 103 | 0 | $`0.80\ [0.74,0.86]`$ | $`0.96\ [0.91,1.01]`$ | $`0.83\ [0.76,0.92]`$ | $`0.79\ [0.71,0.89]`$ |
| Austrian A Bundesliga | 102 | 3 | $`0.77\ [0.72,0.82]`$ | $`0.95\ [0.90,1.01]`$ | $`0.87\ [0.79,0.95]`$ | $`0.84\ [0.76,0.93]`$ |
| Italian Serie A2 Basket | 101 | 6 | $`0.94\ [0.88,1.01]`$ | $`1.00\ [0.95,1.06]`$ | $`1.18\ [1.09,1.28]`$ | $`0.97\ [0.91,1.07]`$ |
| Puerto Rican BSN | 99 | 1 | $`0.89\ [0.83,0.95]`$ | $`1.05\ [0.99,1.12]`$ | $`0.85\ [0.78,0.93]`$ | $`0.81\ [0.73,0.89]`$ |
| French Jeep Elite | 95 | 0 | $`1.04\ [0.98,1.11]`$ | $`1.17\ [1.11,1.25]`$ | $`1.02\ [0.95,1.12]`$ | $`0.91\ [0.84,1.00]`$ |
| Netherlands DBL | 93 | 2 | $`0.85\ [0.79,0.90]`$ | $`1.02\ [0.96,1.07]`$ | $`1.00\ [0.91,1.11]`$ | $`0.85\ [0.78,0.94]`$ |
| Israeli BSL | 91 | 1 | $`0.96\ [0.90,1.03]`$ | $`1.08\ [1.02,1.14]`$ | $`1.07\ [0.98,1.18]`$ | $`0.88\ [0.81,0.97]`$ |
| Canadian Elite Basketball League | 90 | 1 | $`0.84\ [0.79,0.90]`$ | $`0.97\ [0.92,1.03]`$ | $`0.79\ [0.73,0.87]`$ | $`0.77\ [0.70,0.84]`$ |
| Belgium-Scooore League | 83 | 2 | $`0.93\ [0.87,1.00]`$ | $`1.12\ [1.06,1.18]`$ | $`1.04\ [0.96,1.15]`$ | $`0.92\ [0.84,1.03]`$ |
| Spanish ACB | 76 | 1 | $`0.99\ [0.93,1.07]`$ | $`1.21\ [1.15,1.28]`$ | $`1.17\ [1.06,1.32]`$ | $`0.87\ [0.78,0.96]`$ |
| Lithuanian LKL | 76 | 0 | $`0.93\ [0.87,1.01]`$ | $`1.08\ [1.02,1.15]`$ | $`0.96\ [0.88,1.05]`$ | $`0.92\ [0.84,1.02]`$ |
| Kosovo FBK | 75 | 0 | $`0.74\ [0.69,0.79]`$ | $`0.86\ [0.81,0.92]`$ | $`0.79\ [0.71,0.87]`$ | $`0.81\ [0.73,0.90]`$ |
| Macedonian Superleague | 72 | 2 | $`0.76\ [0.70,0.82]`$ | $`0.91\ [0.85,0.97]`$ | $`0.83\ [0.75,0.91]`$ | $`0.87\ [0.79,0.95]`$ |
| Turkish BSL | 69 | 2 | $`1.04\ [0.98,1.11]`$ | $`1.17\ [1.10,1.24]`$ | $`1.00\ [0.90,1.10]`$ | $`0.97\ [0.89,1.09]`$ |
| New Zealand NBL | 66 | 4 | $`0.71\ [0.66,0.77]`$ | $`0.88\ [0.82,0.93]`$ | $`0.78\ [0.72,0.87]`$ | $`0.77\ [0.69,0.84]`$ |
| Turkish TBL | 66 | 3 | $`0.83\ [0.77,0.88]`$ | $`0.90\ [0.85,0.95]`$ | $`0.93\ [0.85,1.03]`$ | $`0.89\ [0.82,0.99]`$ |
| Estonian-Latvian Basketball League | 64 | 5 | $`0.76\ [0.70,0.81]`$ | $`0.90\ [0.84,0.96]`$ | $`0.83\ [0.76,0.92]`$ | $`0.85\ [0.78,0.94]`$ |
| French LNB Pro B | 63 | 1 | $`0.92\ [0.87,1.00]`$ | $`1.10\ [1.04,1.18]`$ | $`0.96\ [0.87,1.07]`$ | $`0.87\ [0.80,0.97]`$ |
| Bulgarian NBL | 62 | 0 | $`0.77\ [0.71,0.84]`$ | $`0.91\ [0.85,0.97]`$ | $`0.84\ [0.77,0.92]`$ | $`0.83\ [0.75,0.92]`$ |
| Mexican LNBP | 62 | 0 | $`0.82\ [0.76,0.88]`$ | $`1.02\ [0.95,1.09]`$ | $`0.84\ [0.77,0.93]`$ | $`0.85\ [0.76,0.95]`$ |
| Serbian KLS | 61 | 7 | $`0.76\ [0.71,0.81]`$ | $`0.97\ [0.92,1.03]`$ | $`0.84\ [0.75,0.93]`$ | $`0.83\ [0.75,0.90]`$ |
| Romanian Divizia A | 59 | 1 | $`0.84\ [0.78,0.91]`$ | $`1.01\ [0.96,1.08]`$ | $`0.91\ [0.81,1.01]`$ | $`0.87\ [0.79,0.97]`$ |
| Chinese CBA | 58 | 0 | $`0.75\ [0.70,0.81]`$ | $`0.87\ [0.81,0.93]`$ | $`0.76\ [0.66,0.85]`$ | $`0.74\ [0.64,0.81]`$ |
| Luxembourg Total League | 57 | 0 | $`0.67\ [0.62,0.72]`$ | $`0.78\ [0.73,0.83]`$ | $`0.91\ [0.81,1.01]`$ | $`0.76\ [0.66,0.85]`$ |
| Bosnian BiH Liga | 56 | 2 | $`0.75\ [0.69,0.81]`$ | $`0.94\ [0.87,1.01]`$ | $`0.86\ [0.77,0.95]`$ | $`0.84\ [0.77,0.93]`$ |
| Slovenian SKL | 55 | 2 | $`0.77\ [0.70,0.83]`$ | $`1.00\ [0.94,1.07]`$ | $`0.92\ [0.84,1.01]`$ | $`0.85\ [0.77,0.94]`$ |
| Euroleague | 52 | 0 | $`1.00\ [0.93,1.08]`$ | $`1.18\ [1.11,1.25]`$ | $`1.05\ [0.96,1.17]`$ | $`0.86\ [0.77,0.95]`$ |
| Adriatic League Liga ABA | 50 | 0 | $`0.95\ [0.87,1.02]`$ | $`1.08\ [1.01,1.15]`$ | $`1.03\ [0.93,1.15]`$ | $`0.85\ [0.75,0.94]`$ |
| Super League Basketball | 49 | 0 | $`0.86\ [0.80,0.94]`$ | $`1.02\ [0.96,1.09]`$ | $`0.85\ [0.77,0.93]`$ | $`0.87\ [0.80,0.96]`$ |
| French NM1 | 46 | 5 | $`0.78\ [0.72,0.85]`$ | $`1.03\ [0.97,1.10]`$ | $`0.80\ [0.73,0.89]`$ | $`0.80\ [0.70,0.90]`$ |
| Norwegian BLNO | 43 | 2 | $`0.57\ [0.51,0.63]`$ | $`0.77\ [0.71,0.82]`$ | $`0.68\ [0.59,0.75]`$ | $`0.70\ [0.60,0.78]`$ |
| Argentinian Liga A | 42 | 0 | $`0.89\ [0.83,0.97]`$ | $`0.97\ [0.90,1.05]`$ | $`1.12\ [1.00,1.29]`$ | $`0.88\ [0.79,1.01]`$ |
| Ukrainian Superleague | 42 | 0 | $`0.80\ [0.74,0.87]`$ | $`0.95\ [0.89,1.02]`$ | $`0.88\ [0.78,1.00]`$ | $`0.87\ [0.78,1.00]`$ |
| Lithuanian NKL | 38 | 15 | $`0.68\ [0.63,0.74]`$ | $`0.94\ [0.88,0.99]`$ | $`0.80\ [0.70,0.90]`$ | $`0.79\ [0.69,0.87]`$ |
| French LNB Espoirs | 0 | 15 | $`0.69\ [0.62,0.77]`$ | $`0.94\ [0.87,1.02]`$ | $`0.75\ [0.65,0.85]`$ | $`0.83\ [0.74,0.91]`$ |

League factors for entrants, with 95% intervals from resampling pairs, ordered by the number of later-career pairs. Names are the data provider’s.

</div>

#### The rule tested forward.

We tested the rule forward. For each season, every constant was estimated from pairs completed before it (Table 7). Taking an entrant’s scoring rate abroad as his college rate gave a mean absolute error of 4.6 points per 40 minutes; the rule’s error was 2.8. Nearly all of that gain comes from rescaling and carry-over alone, which are the same for every entrant. On average, the league, position, and age factors add little. The rule also cut the error for rebounds, assists, and three-point attempts. For three-point percentage its mean absolute error was 4.3 percentage points, against 5.6 for the raw percentage and 4.5 for the entrants’ average.

<div id="tab:rulecheck">

<table style="width:31%;">
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<colgroup>
<col style="width: 31%" />
<col />
<col />
<col />
<col />
</colgroup>
<thead>
<tr>
<th style="text-align: left;"><strong>Mean absolute error, per 40 minutes</strong></th>
<th style="text-align: left;"><strong>Points</strong></th>
<th style="text-align: left;"><strong>Rebounds</strong></th>
<th style="text-align: left;"><strong>Assists</strong></th>
<th style="text-align: left;"><strong>Three-point attempts</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Raw rate abroad</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">One factor with carry-over</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Rule of Equation 5.1 of the paper</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">rule minus one factor</td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.04</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.27, <span class="math inline">+</span>0.19]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.05</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.20, <span class="math inline">+</span>0.10]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.01</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.06, <span class="math inline">+</span>0.05]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.01</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.08, <span class="math inline">+</span>0.06]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">The model’s own rate</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Rule distilled from the model</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Factor from that entrant</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Rule built on later careers</td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">difference</td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">−</span>1.08</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">−</span>1.93, <span class="math inline">−</span>0.18]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">−</span>0.92</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">−</span>1.29, <span class="math inline">−</span>0.59]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.26</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.59, <span class="math inline">+</span>0.04]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: left;"><div id="tab:rulecheck">
<table>
<caption>The translation rule tested forward. For each season from 2018–19 to 2024–25, every constant was estimated from pairs completed before the season and applied to that season’s entrants with at least 200 minutes abroad and 200 in college. Upper block: all such entrants; the model’s own rate is its expected per-40 rate at a common destination and a 20-minute role. Lower block: entrants from a league from which exactly one earlier entrant had been recruited. Differences have 95% intervals from resampling entrants; bold intervals exclude zero. A dash marks a statistic whose printed rule is the one factor itself.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">−</span>1.03</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">−</span>1.55, <span class="math inline">−</span>0.56]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
</tbody>
</table>

</div>

Later careers improve heuristic translation where direct evidence is thin. When only one earlier entrant had been recruited from a league, a factor estimated from him gave his successors’ scoring a mean absolute error of 4.6 points per 40 minutes. The rule built on later careers cut it to 3.5. It also did better for rebounds and three-point attempts. With three earlier entrants the advantage remained clear only for three-point attempts, and with five no difference was detectable. That is the situation of most leagues: of the 56 leagues our entrants were recruited from, 45 had fewer than five.

#### The model against the rule.

The neural model forecasts these rates more accurately than Equation 5.1 of the paper estimated on the paired careers. We compared the two on the same 115 entrant seasons. The model’s forecast for each entrant is its expected rate at a common destination and a 20-minute role. For points per 40 minutes, the model’s mean absolute error is 2.38, compared to 2.78 for the rule (difference $`-`$<!-- -->0.40, 95% interval $`-`$<!-- -->0.69 to $`-`$<!-- -->0.12). For rebounds, the errors are 1.08 and 1.25.

#### The distilled rule.

We also estimated the constants of Equation 5.1 of the paper from the model’s expected rates instead of from observed college rates. The fit used earlier entrants and 1,088 to 1,461 international players a season who never entered the NCAA. This is distillation \[hinton2015\]: a simpler model is fitted to the predictions of a more complex one. The distilled rule’s mean absolute error for points is 2.83. Its difference from the rule estimated on paired careers is not distinguishable from zero ($`+`$<!-- -->0.06, interval $`-`$<!-- -->0.17 to $`+`$<!-- -->0.27). Its points rates correlate 0.61 with the model’s, against 0.92 to 0.94 for rebounds, assists, and three-point attempts. Equation 5.1 of the paper therefore cannot reproduce the model’s scoring forecasts. The rule estimated on paired careers serves as a quick approximation; the model’s forecast is more accurate.

</details>

<details>
<summary><b>Results by statistic: all first-year players, baselines, and calibration</b></summary>

The final model, five fits per version mixed, 2025–26. The baselines are refitted on every season before 2025–26 and read the same static inputs plus lower-division season lines and international season totals.

<div id="tab:testtotals">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Improvement \[95% interval\]** |
|:---|---:|---:|---:|---:|
| Games played | 294 | 6.19 | 6.06 | $`-`$<!-- -->2.1% \[$`-`$<!-- -->6.4, $`+`$<!-- -->2.2\] |
| Minutes | 294 | 163.4 | 158.4 | $`-`$<!-- -->3.2% \[$`-`$<!-- -->8.9, $`+`$<!-- -->2.5\] |
| Points | 294 | 58.5 | 58.0 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->6.8, $`+`$<!-- -->4.9\] |
| Rebounds | 294 | 28.4 | 28.0 | $`-`$<!-- -->1.2% \[$`-`$<!-- -->7.2, $`+`$<!-- -->4.5\] |
| Assists | 294 | 12.3 | 12.3 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->5.6, $`+`$<!-- -->5.0\] |
| Steals + blocks | 294 | 8.35 | 8.37 | $`+`$<!-- -->0.2% \[$`-`$<!-- -->5.8, $`+`$<!-- -->5.5\] |
| Turnovers | 294 | 10.2 | 9.88 | $`-`$<!-- -->3.1% \[$`-`$<!-- -->8.4, $`+`$<!-- -->2.1\] |
| Three-point attempts | 294 | 19.7 | 19.5 | $`-`$<!-- -->1.3% \[$`-`$<!-- -->7.6, $`+`$<!-- -->4.3\] |
| Three-pointers made | 294 | 6.78 | 6.68 | $`-`$<!-- -->1.5% \[$`-`$<!-- -->7.8, $`+`$<!-- -->4.3\] |
| Two-point attempts | 294 | 27.8 | 28.0 | $`+`$<!-- -->0.5% \[$`-`$<!-- -->5.4, $`+`$<!-- -->6.0\] |
| Two-pointers made | 294 | 14.8 | 15.1 | $`+`$<!-- -->2.2% \[$`-`$<!-- -->3.7, $`+`$<!-- -->7.6\] |
| Free-throw attempts | 294 | 16.2 | 16.4 | $`+`$<!-- -->1.5% \[$`-`$<!-- -->4.0, $`+`$<!-- -->6.5\] |
| Free throws made | 294 | 11.7 | 11.7 | $`+`$<!-- -->0.2% \[$`-`$<!-- -->5.2, $`+`$<!-- -->5.3\] |

International entrants, 2025–26: season totals, all 13. Entries are the CRPS in the statistic’s own units (lower is better). Improvement is the relative reduction in CRPS from the forward-only model to the bidirectional model, with a 95% interval from resampling players; each version is the mixture of its five fits.

</div>

<div id="tab:testall">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Improvement \[95% interval\]** |
|:---|---:|---:|---:|---:|
| Points per 40 | 1,071 | 2.25 | 2.26 | $`+`$<!-- -->0.9% \[$`-`$<!-- -->0.4, $`+`$<!-- -->2.1\] |
| Rebounds per 40 | 1,071 | 0.92 | 0.93 | $`+`$<!-- -->1.0% \[$`-`$<!-- -->0.4, $`+`$<!-- -->2.3\] |
| Assists per 40 | 1,071 | 0.63 | 0.63 | $`+`$<!-- -->0.5% \[$`-`$<!-- -->0.7, $`+`$<!-- -->1.7\] |
| Steals + blocks per 40 | 1,071 | 0.45 | 0.45 | $`-`$<!-- -->0.2% \[$`-`$<!-- -->1.2, $`+`$<!-- -->0.9\] |
| Turnovers per 40 | 1,071 | 0.44 | 0.45 | $`+`$<!-- -->1.4% \[$`+`$<!-- -->0.2, $`+`$<!-- -->2.5\] |
| Field-goal attempts per 40 | 1,071 | 1.61 | 1.61 | $`+`$<!-- -->0.6% \[$`-`$<!-- -->0.7, $`+`$<!-- -->1.7\] |
| Three-point attempts per 40 | 1,071 | 1.11 | 1.11 | $`+`$<!-- -->0.4% \[$`-`$<!-- -->1.1, $`+`$<!-- -->1.7\] |
| Free-throw attempts per 40 | 1,071 | 0.91 | 0.93 | $`+`$<!-- -->1.9% \[$`+`$<!-- -->0.7, $`+`$<!-- -->3.0\] |
| Share of attempts from three | 1,089 | 8.88 | 8.87 | $`-`$<!-- -->0.0% \[$`-`$<!-- -->1.8, $`+`$<!-- -->1.7\] |
| Two-point % | 956 | 4.66 | 4.64 | $`-`$<!-- -->0.3% \[$`-`$<!-- -->1.3, $`+`$<!-- -->0.6\] |
| Three-point % | 743 | 3.81 | 3.80 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.2, $`+`$<!-- -->0.8\] |
| Free-throw % | 773 | 5.81 | 5.81 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.3, $`+`$<!-- -->1.2\] |
| Games played | 1,748 | 6.16 | 6.15 | $`-`$<!-- -->0.3% \[$`-`$<!-- -->1.2, $`+`$<!-- -->0.7\] |
| Minutes | 1,748 | 155.8 | 155.1 | $`-`$<!-- -->0.4% \[$`-`$<!-- -->1.6, $`+`$<!-- -->0.7\] |
| Points | 1,748 | 59.8 | 59.9 | $`+`$<!-- -->0.2% \[$`-`$<!-- -->0.9, $`+`$<!-- -->1.4\] |
| Rebounds | 1,748 | 24.7 | 24.8 | $`+`$<!-- -->0.3% \[$`-`$<!-- -->1.0, $`+`$<!-- -->1.6\] |
| Assists | 1,748 | 12.0 | 12.0 | $`-`$<!-- -->0.2% \[$`-`$<!-- -->1.3, $`+`$<!-- -->1.0\] |
| Steals + blocks | 1,748 | 8.29 | 8.30 | $`+`$<!-- -->0.1% \[$`-`$<!-- -->1.0, $`+`$<!-- -->1.3\] |
| Turnovers | 1,748 | 9.23 | 9.15 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->2.0, $`+`$<!-- -->0.3\] |
| Three-point attempts | 1,748 | 19.8 | 19.8 | $`+`$<!-- -->0.1% \[$`-`$<!-- -->1.2, $`+`$<!-- -->1.3\] |
| Three-pointers made | 1,748 | 6.94 | 6.95 | $`+`$<!-- -->0.0% \[$`-`$<!-- -->1.3, $`+`$<!-- -->1.3\] |
| Two-point attempts | 1,748 | 28.9 | 29.0 | $`+`$<!-- -->0.2% \[$`-`$<!-- -->1.0, $`+`$<!-- -->1.5\] |
| Two-pointers made | 1,748 | 15.1 | 15.2 | $`+`$<!-- -->0.6% \[$`-`$<!-- -->0.7, $`+`$<!-- -->1.9\] |
| Free-throw attempts | 1,748 | 17.0 | 17.2 | $`+`$<!-- -->0.9% \[$`-`$<!-- -->0.2, $`+`$<!-- -->2.1\] |
| Free throws made | 1,748 | 12.4 | 12.5 | $`+`$<!-- -->0.6% \[$`-`$<!-- -->0.5, $`+`$<!-- -->1.7\] |

All first-year players, 2025–26: every statistic. Entries are the CRPS in the statistic’s own units (lower is better); thresholds as in Table 14. Improvement is the relative reduction in CRPS from the forward-only model to the bidirectional model, with a 95% interval from resampling players; each version is the mixture of its five fits.

</div>

<div id="tab:testbasee">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Ridge** | **Boosted trees** | **Gaussian process** |
|:---|---:|---:|---:|---:|---:|---:|
| Points per 40 | 198 | **1.92** | 2.04 | 2.08 | 2.04 | 2.01 |
| Rebounds per 40 | 198 | **0.93** | 0.97 | 1.07 | 1.02 | 1.01 |
| Assists per 40 | 198 | **0.57** | 0.60 | 0.66 | 0.64 | 0.61 |
| Steals + blocks per 40 | 198 | **0.39** | 0.40 | 0.46 | 0.45 | 0.46 |
| Turnovers per 40 | 198 | **0.38** | 0.41 | 0.47 | 0.45 | 0.44 |
| Field-goal attempts per 40 | 198 | **1.39** | 1.47 | 1.50 | 1.53 | 1.47 |
| Three-point attempts per 40 | 198 | **0.97** | 1.02 | 1.27 | 1.30 | 1.23 |
| Free-throw attempts per 40 | 198 | **0.78** | 0.83 | 0.95 | 0.87 | 0.88 |
| Share of attempts from three | 203 | **7.73** | 8.44 | 11.2 | 11.0 | 10.5 |
| Two-point % | 178 | 4.66 | 4.72 | 4.84 | 4.68 | **4.64** |
| Three-point % | 124 | 3.57 | 3.54 | 3.87 | 3.55 | **3.49** |
| Free-throw % | 141 | 6.33 | 6.53 | 6.88 | 6.47 | **6.31** |
| Games played | 294 | 6.19 | **6.06** | 6.97 | 6.66 | 6.80 |
| Minutes | 294 | 163.4 | **158.4** | 170.9 | 159.8 | 167.1 |
| Points | 294 | 58.5 | **58.0** | 60.9 | 59.3 | 59.7 |
| Rebounds | 294 | 28.4 | **28.0** | 29.9 | 28.7 | 29.2 |
| Assists | 294 | 12.3 | **12.3** | 13.4 | 12.9 | 13.2 |
| Steals + blocks | 294 | **8.35** | 8.37 | 8.96 | 8.71 | 8.88 |
| Turnovers | 294 | 10.2 | **9.88** | 11.0 | 10.6 | 10.5 |
| Three-point attempts | 294 | 19.7 | 19.5 | 20.3 | **19.4** | 19.9 |
| Three-pointers made | 294 | 6.78 | **6.68** | 6.87 | 6.72 | 6.70 |
| Two-point attempts | 294 | **27.8** | 28.0 | 30.4 | 29.2 | 29.4 |
| Two-pointers made | 294 | **14.8** | 15.1 | 16.0 | 15.9 | 15.8 |
| Free-throw attempts | 294 | **16.2** | 16.4 | 18.0 | 17.1 | 17.3 |
| Free throws made | 294 | **11.7** | 11.7 | 12.8 | 12.3 | 12.2 |

International entrants, 2025–26: CRPS of every forecast on every statistic (lower is better; the lowest in each row is bold). Per-40 rates and percentages as in Table 14.

</div>

<div id="tab:testbasea">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Ridge** | **Boosted trees** | **Gaussian process** |
|:---|---:|---:|---:|---:|---:|---:|
| Points per 40 | 1,071 | **2.25** | 2.26 | 2.31 | 2.28 | 2.27 |
| Rebounds per 40 | 1,071 | **0.92** | 0.93 | 1.00 | 0.93 | 0.95 |
| Assists per 40 | 1,071 | **0.63** | 0.63 | 0.66 | 0.63 | 0.63 |
| Steals + blocks per 40 | 1,071 | 0.45 | **0.45** | 0.48 | 0.45 | 0.46 |
| Turnovers per 40 | 1,071 | **0.44** | 0.45 | 0.49 | 0.48 | 0.48 |
| Field-goal attempts per 40 | 1,071 | **1.61** | 1.61 | 1.64 | 1.63 | 1.61 |
| Three-point attempts per 40 | 1,071 | **1.11** | 1.11 | 1.26 | 1.21 | 1.20 |
| Free-throw attempts per 40 | 1,071 | **0.91** | 0.93 | 0.95 | 0.92 | 0.93 |
| Share of attempts from three | 1,089 | 8.88 | **8.87** | 10.6 | 9.82 | 9.78 |
| Two-point % | 956 | 4.66 | **4.64** | 4.78 | 4.75 | 4.77 |
| Three-point % | 743 | 3.81 | 3.80 | 3.85 | 3.80 | **3.77** |
| Free-throw % | 773 | 5.81 | **5.81** | 6.05 | 5.90 | 5.89 |
| Games played | 1,748 | 6.16 | **6.15** | 6.79 | 6.54 | 6.67 |
| Minutes | 1,748 | 155.8 | **155.1** | 161.6 | 155.8 | 158.6 |
| Points | 1,748 | **59.8** | 59.9 | 61.9 | 60.3 | 61.2 |
| Rebounds | 1,748 | **24.7** | 24.8 | 25.6 | 24.8 | 25.1 |
| Assists | 1,748 | 12.0 | **12.0** | 12.6 | 12.0 | 12.3 |
| Steals + blocks | 1,748 | 8.29 | 8.30 | 8.54 | **8.24** | 8.36 |
| Turnovers | 1,748 | 9.23 | **9.15** | 9.56 | 9.29 | 9.42 |
| Three-point attempts | 1,748 | **19.8** | 19.8 | 20.7 | 20.1 | 20.3 |
| Three-pointers made | 1,748 | **6.94** | 6.95 | 7.20 | 7.00 | 7.05 |
| Two-point attempts | 1,748 | **28.9** | 29.0 | 30.2 | 29.5 | 29.6 |
| Two-pointers made | 1,748 | **15.1** | 15.2 | 15.8 | 15.5 | 15.6 |
| Free-throw attempts | 1,748 | **17.0** | 17.2 | 17.7 | 17.4 | 17.6 |
| Free throws made | 1,748 | **12.4** | 12.5 | 13.0 | 12.8 | 12.8 |

All first-year players, 2025–26: CRPS of every forecast on every statistic (lower is better; the lowest in each row is bold). Per-40 rates and percentages as in Table 14.

</div>

<div id="tab:testcal">

<table>
<caption>Calibration of season minutes and points, 2025–26. Coverage is the share of players inside the central 90% interval (nominal 0.90). Dispersion (minutes) is the squared error of the predictive mean over the predictive variance (1 when they match; above 1, intervals too narrow). Brier is the score of the forecast probability of playing at least 400 minutes (lower is better).</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td colspan="4" style="text-align: center;"><strong>International entrants</strong></td>
<td colspan="4" style="text-align: center;"><strong>All first-year</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td colspan="2" style="text-align: center;"><strong>90% coverage</strong></td>
<td style="text-align: right;"><strong>Disp.</strong></td>
<td style="text-align: right;"><strong>Brier</strong></td>
<td colspan="2" style="text-align: center;"><strong>90% coverage</strong></td>
<td style="text-align: right;"><strong>Disp.</strong></td>
<td style="text-align: right;"><strong>Brier</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Forecast</strong></td>
<td style="text-align: right;"><strong>Min.</strong></td>
<td style="text-align: right;"><strong>Pts.</strong></td>
<td style="text-align: right;"><strong>Min.</strong></td>
<td style="text-align: right;"><strong>400+</strong></td>
<td style="text-align: right;"><strong>Min.</strong></td>
<td style="text-align: right;"><strong>Pts.</strong></td>
<td style="text-align: right;"><strong>Min.</strong></td>
<td style="text-align: right;"><strong>400+</strong></td>
</tr>
<tr>
<td style="text-align: left;">Bidirectional</td>
<td style="text-align: right;">0.92</td>
<td style="text-align: right;">0.91</td>
<td style="text-align: right;">1.02</td>
<td style="text-align: right;">0.220</td>
<td style="text-align: right;">0.95</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.99</td>
<td style="text-align: right;">0.193</td>
</tr>
<tr>
<td style="text-align: left;">Forward-only</td>
<td style="text-align: right;">0.95</td>
<td style="text-align: right;">0.90</td>
<td style="text-align: right;">1.04</td>
<td style="text-align: right;">0.218</td>
<td style="text-align: right;">0.96</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.98</td>
<td style="text-align: right;">0.192</td>
</tr>
<tr>
<td style="text-align: left;">Ridge</td>
<td style="text-align: right;">0.92</td>
<td style="text-align: right;">0.89</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.226</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.92</td>
<td style="text-align: right;">0.90</td>
<td style="text-align: right;">0.196</td>
</tr>
<tr>
<td style="text-align: left;">Boosted trees</td>
<td style="text-align: right;">0.94</td>
<td style="text-align: right;">0.90</td>
<td style="text-align: right;">0.92</td>
<td style="text-align: right;">0.216</td>
<td style="text-align: right;">0.95</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.83</td>
<td style="text-align: right;">0.193</td>
</tr>
<tr>
<td style="text-align: left;">Gaussian process</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.92</td>
<td style="text-align: right;">1.02</td>
<td style="text-align: right;">0.227</td>
<td style="text-align: right;">0.94</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.196</td>
</tr>
</tbody>
</table>

</div>

<div id="tab:history">

| **International entrants, 2025–26** | **Players** | **Gain \[95% interval\]** |
|:---|---:|---:|
| With club or youth games | 237 | \+$`0.56\ [`$+$`0.33,`$+$`0.80]`$ |
| National-team games only | 57 | \+$`0.20\ [`$-$`0.13,`$+$`0.53]`$ |
| Difference |  | \+$`0.37\ [`$-$`0.04,`$+$`0.77]`$ |

The later-career gain for international entrants by kind of pre-college games: log score per player, the bidirectional against the forward-only model, each the mixture of its five fits. A descriptive breakdown specified before it was computed.

</div>

</details>

<details>
<summary><b>Identification from Three Sets of Players</b></summary>

<div class="proposition">

<span id="supp-prop:identification" label="supp-prop:identification"></span> Fix a league and the time between an entrant’s last season in it and his first NCAA season. Under A1–A6, the population distributions of three sets of player data determine the distribution of an entrant’s first NCAA season given his box scores in the league and his observed profiles, which give his age, the competitions he played in, and the team he joins. The three sets are college players with two NCAA seasons, former NCAA players who later played in the league, and entrants before college, and none of them includes an entrant’s NCAA season.

</div>

Write $`U`$ for a player’s ability in the earlier season and $`V`$ for his ability in the later season. Ability is a single number in an interval $`\mathcal H`$. For former players the league season is the later one, so their league box scores measure $`V`$. For entrants it is the earlier one, so their league box scores measure $`U`$. A season profile $`z`$ gives the player’s age, the competition, and for an NCAA season the team, and $`z^+`$ is the profile of a later NCAA season. A transition profile $`w`$ gives his starting age, the elapsed time, and the setting in which he develops. We write $`\mathcal C`$, $`\mathcal R`$, and $`\mathcal T`$ for college players with two NCAA seasons, former NCAA players who later played in the league, and entrants, $`d`$ for any one of these groups, $`P=(Z^-,W,Z^+)`$ for a player’s observed profiles with lowercase letters for their values, and $`Q_{l,z}(\cdot\mid u)`$ for the distribution of box scores in league $`l`$ at season profile $`z`$ and ability $`u`$. All distributions below condition on the relevant profiles, and statements about distributions hold up to sets of probability zero.

For an entrant from league $`l`$, let $`Q_l(x\mid u)`$, the distribution $`Q_{l,z}`$ at his season profile $`z`$ in the league, be the likelihood of his league box scores $`x`$ at ability $`u`$, and $`B(y\mid u)`$ the density of his first NCAA season $`y`$ given that same starting ability. For example, $`y`$ can be whether he plays at least 400 minutes. $`B`$ covers both how his ability changes before his first NCAA season and how he performs in that season at his new ability. Let $`\pi_l`$ be the ability density of entrants from that league with his age and competitions who join the same team. The forecast is
``` math
 p_{\mathcal T}(y\mid x)
 =\int_{\mathcal H} B(y\mid u)\,
 \underbrace{\frac{Q_l(x\mid u)\,\pi_l(u)}
 {\int_{\mathcal H} Q_l(x\mid u')\,\pi_l(u')\,du'}}
 _{\text{entrant's ability density given }x}\,du .
 ```
Every developmental transition in the proof runs forward in time.

## Conditions

Write $`S_1`$ and $`S_2`$ for scalar summaries of two disjoint halves of a college season, such as its odd and even team games. Let $`K_w(v\mid u)`$ be the density of later ability given starting ability. For a measurement density $`q`$ write $`(L_q g)(o)=\int q(o\mid r)g(r)\,dr`$. We call $`L_q`$ injective, $`\ker L_q=\{0\}`$, if $`L_q g=0`$ implies $`g=0`$ almost everywhere for every bounded integrable $`g`$. Densities of box scores use fixed reference measures, including counting measure for counts.

A1. Performance and Development.  
Let $`O^-`$ and $`O^+`$ be a player’s box scores in the earlier and later seasons, and $`H_1`$ and $`H_2`$ those of the two halves of a college season played at ability $`U_t`$. Given ability, box scores from different seasons and from the two halves are independent, each season’s box scores depend only on that season’s ability, and given current ability, later ability does not depend on earlier ability. In every group $`d`$,
``` math
\begin{gathered}
 f_d(o^-,o^+\mid u,v,p)=M^-_{d,p}(o^-\mid u)\,M^+_{d,p}(o^+\mid v),\qquad
 H_1\perp H_2\mid(U_t,P,d),\\
 \mathcal L(U_{t+1}\mid U_{0:t},P,d)=\mathcal L(U_{t+1}\mid U_t,P,d),
 \end{gathered}
```
where $`\mathcal L`$ denotes a distribution. This rules out a shock shared by both halves, such as an injury or a change of role, unless it is subsumed by his profile. Statistics within a half season or within his league box scores may be dependent.

A2. Common Distributions and Selection.  
Write $`c^t`$ for the competition at season profile $`z^t`$, $`t\in\{-,+\}`$. In every group $`d`$,
``` math
M^t_{d,p}(o\mid a)=M_{c^t,z^t}(o\mid a),\qquad f_d(v\mid u,p)=K_w(v\mid u),
```
with $`M_{l,z}=Q_{l,z}`$ for league $`l`$. Box scores therefore depend only on ability, the competition, and the season’s profile, and development only on starting ability and the transition profile. At the same starting ability and recorded transition profile, entrants and returning NCAA players have the same distribution of subsequent ability, and at the same subsequent ability and recorded NCAA profile, they have the same distribution of college box scores, including minutes played. Development does not depend on where the later season is played, and an entrant’s league box scores do not depend on the team he joins. The groups differ only in their starting ability densities $`\pi_d(\cdot\mid p)`$.

A3. Informative College Observations.  
In each college calibration sample, $`(S_1,S_2,Y^+)`$ with latent ability $`U`$ satisfies the assumptions of Theorem 1 of Hu and Schennach \[hu2008\], where $`Y^+`$ denotes the box scores of the later NCAA season, game by game. The two summaries and $`U`$ are jointly continuous with the density bounds required there. With $`A_z=f_{S_1\mid U}`$ at college profile $`z`$ and $`b_u=f_{Y^+\mid U=u}`$, the remaining conditions are
``` math
\ker L_{A_z}=\ker L_{S_2\mid S_1}=\{0\},\qquad
 \Pr\{b_u(Y^+)\ne b_{u'}(Y^+)\}>0\ \ (u\ne u'),\qquad
 m[A_z(\cdot\mid u)]=u,
```
where the probability is under the marginal distribution of $`Y^+`$ and $`m`$ is a known functional, such as the median, common to every college profile. The last condition anchors ability to the same scale across ages. Box-score summaries are discrete, and a half with no appearances puts mass at zero. As such, the continuous calibration is an idealization. The step also holds when ability takes finitely many values, with discrete summaries that have finitely many categories, one for no appearances. Let $`A_j`$ hold the probabilities of $`S_j`$ given each of the $`k`$ values of ability. It requires every value to occur in the calibration sample and
``` math
\operatorname{rank}A_1=\operatorname{rank}A_2=k,\qquad
 \mathcal L(Y^+\mid U=i)\ne\mathcal L(Y^+\mid U=i')\ \ (i\ne i').
```
Kruskal’s theorem, applied to the two summaries and a finite partition of $`Y^+`$ that separates its distributions, then identifies the summaries’ distributions and the distribution of ability up to a relabeling of the values \[allman2009\]. For any event of $`Y^+`$, its joint probabilities with $`S_1`$ form the vector $`A_1\operatorname{diag}(\rho)\,b`$, where $`\rho`$ holds the probabilities of the values and $`b`$ the event’s probability at each value. Full column rank of $`A_1`$ recovers $`b`$, and the known functional fixes the labels. With sums in place of integrals the proof below carries over, and A5 and A6 become rank conditions.

A4. Coverage.  
All starting and transition densities are bounded and supported on $`\mathcal H`$. Starting ability has positive density almost everywhere on $`\mathcal H`$ in each college calibration sample. Write $`\mu_d^J`$ for the distribution of profile $`J`$ in group $`d`$, $`\mathcal C_{\mathcal R}`$ for the college pairs used for former players’ transitions, and $`\mu\ll\eta`$ if every set of profiles with probability zero under $`\eta`$ has probability zero under $`\mu`$, which for discrete profiles means positive probability where it is needed.

- $`\mu_{\mathcal T}^{(W,Z^+)}\ll\mu_{\mathcal C}^{(W,Z^+)}`$. The entrants’ transition and destination NCAA profiles occur together in college pairs (Step 1).

- $`\mu_{\mathcal R}^{W}\ll\mu_{\mathcal C_{\mathcal R}}^{W}`$ and $`\mu_{\mathcal C_{\mathcal R}}^{Z^+},\,\mu_{\mathcal R}^{Z^-}\ll\mu_{\mathcal C}^{Z^-}`$. The former players’ transition profiles occur in college pairs, and both the later NCAA profiles of those pairs and the former players’ starting NCAA profiles occur as starting profiles in college pairs (Steps 1 and 2).

- $`\mu_{\mathcal T}^{Z^-}\ll\mu_{\mathcal R}^{Z^+}`$. The entrants’ league profiles occur among former players’ later league seasons (Step 2).

Pooling ages or settings assumes that the corresponding distribution is the same across them.

A5. Informative League Observations.  
At each required league profile $`z`$, $`\ker L_{Q_{l,z}}=\{0\}`$. Thus the distribution of league box scores distinguishes entrant ability densities.

A6. Development Preserves Enough Information.  
At the former players’ profiles, let $`\pi_{\mathcal R}`$ be their starting ability density. For every bounded measurable $`h`$ on $`\mathcal H`$, assume
``` math
\begin{gathered}
 \int_{\mathcal H} h(v)K_w(v\mid u)\,dv=0
 \quad\text{for }\pi_{\mathcal R}\text{-almost every }u \\
 \Longrightarrow\quad h=0\quad\text{Lebesgue-almost everywhere on }\mathcal H .
 \end{gathered}
```
This bounded completeness condition means two different league performance curves never produce the same averages after former players develop (Step 2). It can hold and still give imprecise estimates. With two ability values, if a player reaches the higher later value with probability 0.49 from the lower start and 0.51 from the higher, a league difference between the later values shows up among former players at 2% of its size, and recovering it multiplies estimation error by 50.

## Proof

We want to show that, under conditions A1–A6, any two models that give the same distribution of the three groups’ observed data also give the same forecast $`p_{\mathcal T}(y\mid x)`$ in Equation (H.1). The forecast depends on the model only through $`B`$, $`Q_l`$, and $`\pi_l`$, so it suffices to show that the observed data determine each of them.

*1. College careers identify performance and development.* Given starting ability $`U`$, the two half-season summaries and the later season’s box scores $`Y^+`$ are independent (A1–A2). With $`S_1`$ as the measurement and $`S_2`$ as the instrument, A3 identifies the distribution $`A_z(s\mid u)`$ of $`S_1`$ and the distribution of $`Y^+`$ given starting ability, and hence the distribution $`B_{w,z^+}(y\mid u)`$ of any outcome $`y`$ computed from $`Y^+`$. By A4 these distributions are known for Lebesgue-almost every $`u`$ on the common scale. At the entrants’ transition and destination profiles, which occur in college pairs (A4), A2 gives the $`B`$ in Equation (H.1).

Now take college pairs with a former player’s transition profile $`w`$. The first-half summary of their later season is computed from $`Y^+`$, so its density $`D(s\mid u)`$ given starting ability is known. College pairs that *start* at that later profile give, by A3, the distribution $`A_{z^+}`$ of that summary at later ability, on the same scale. Hence
``` math
D(s\mid u)=\int_{\mathcal H}A_{z^+}(s\mid v)K_w(v\mid u)\,dv .
```
Injectivity of $`L_{A_{z^+}}`$ identifies $`K_w(\cdot\mid u)`$ for almost every $`u`$ \[hu2017\]. By A2 the same development distribution applies to the former players.

*2. Former players identify the league performance distribution.* Consider a league event $`E`$, such as averaging at least ten points per game. Let $`C_E(u)`$ be its probability given ability *in college* and $`q_E(v)`$ its probability given ability *when the league games were played*. Let $`s`$ be the first-half summary of a former player’s college season, with the calibrated distribution $`A`$ at the former players’ starting profile. By A1–A4, their paired box scores have joint density
``` math
f_{\mathcal R}(s,E)=\bigl(L_A[\pi_{\mathcal R}C_E]\bigr)(s),
 \qquad
 C_E(u)=\int_{\mathcal H}q_E(v)K_w(v\mid u)\,dv .
```
In the first equation, taking $`E`$ to include every possible set of league box scores identifies $`\pi_{\mathcal R}`$ by injectivity. Taking any $`E`$ then identifies $`C_E`$ for $`\pi_{\mathcal R}`$-almost every $`u`$ by division where the density is positive. In the second equation, two candidate event probabilities have a bounded difference whose average is zero. A6 makes them equal almost everywhere. A finite sequence of game-statistic vectors has a countable determining class of events, so the entire league distribution is identified outside one null set of abilities. A2 and A4 carry that distribution to the entrants’ league profiles.

*3. Entrants identify their own ability distribution.* Their observed league box scores have density $`f_{\mathcal T}=L_{Q_l}\pi_l`$ (A2). The league distribution is now known, so A5 identifies $`\pi_l`$. Given $`U`$ and the profiles, an entrant’s league box scores and his first NCAA season are independent (A1–A2). With $`B`$ from Step 1 and $`Q_l`$ from Step 2, Bayes’ rule gives Equation (H.1) for almost every $`x`$ under the distribution of entrants’ box scores. The forecast averages over the distribution of the entrant’s ability given his league box scores and profiles, so it never needs a single estimate of that ability. $`\square`$

</details>

<details>
<summary><b>Identification: An Extension</b></summary>

This paragraph accompanies the proof of Proposition 1 (Section “Identification from Three Sets of Players”).

*Selection on observed college games.* There is a second way to justify Step 2 if selection abroad depends on how the player performed in college. Suppose a league outcome is defined for the source college population and observed for the former-player group. Conditional on the player’s full earlier college box scores and observed profiles, assume that observation of the league outcome is independent of its value and has positive probability. Then its conditional distribution given those box scores is available from former players. Integrating it against the observed distribution of full college box scores in the source population recovers their joint distribution with league outcomes. Step 2 applies to that population under A1, the common performance and development distributions, and A6 for its starting ability distribution.

</details>

<details>
<summary><b>Dependencies in the Season Law</b></summary>

Figure 4 draws the season law of Section 3.4 of the paper and Table 2 of the paper as a graph: what each quantity depends on, in the order a season is simulated.

On the 2024–25 validation season these dependencies improved the CRPS of first-year players’ season minutes by 1.9% and of their points by 3.0%, left per-40 rates unchanged, and raised the coverage of the 90% intervals for season minutes from 0.88 to 0.94.

<figure id="fig:seasonlaw" data-latex-placement="!htbp">
<img src="assets/paper/fig_season_law.png" />
<figcaption>The season law as a dependency graph, read from the schedule <span class="math inline"><em>S</em></span> on the left along the arrows. The network’s output <span class="math inline"><em>u</em></span> sets the parameters of every quantity; arrows show what else each quantity depends on, in the order a season is simulated. Grey arrows hold by definition: the schedule caps appearances; appearances cap starts and, with overtime, the minutes available; minutes set the exposure for production; attempts cap makes. Teal arrows are estimated from data: the share of games a player appears in shapes the player’s starts and minutes per appearance, starts also shape minutes per appearance, and minutes per game shape every per-40 rate. Points follow from makes (dashed).</figcaption>
</figure>

</details>

<details>
<summary><b>The 2025–26 Season in Detail</b></summary>

Table 14 gives the comparison of the paper’s Section 4.2 of the paper statistic by statistic, and Table 15 sets the season’s forecasts of minutes and points against ridge regression, boosted trees, and a Gaussian process.

<div id="tab:testrates">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Improvement \[95% interval\]** |
|:---|---:|---:|---:|---:|
|  |  |  |  |  |
| Points per 40 | 198 | 1.92 | 2.04 | **$`+`$<!-- -->5.9% \[$`+`$<!-- -->0.7, $`+`$<!-- -->11.0\]** |
| Rebounds per 40 | 198 | 0.93 | 0.97 | $`+`$<!-- -->5.0% \[$`-`$<!-- -->0.5, $`+`$<!-- -->10.5\] |
| Assists per 40 | 198 | 0.57 | 0.60 | $`+`$<!-- -->4.6% \[$`-`$<!-- -->0.5, $`+`$<!-- -->9.3\] |
| Steals + blocks per 40 | 198 | 0.39 | 0.40 | $`+`$<!-- -->3.5% \[$`-`$<!-- -->1.1, $`+`$<!-- -->7.8\] |
| Turnovers per 40 | 198 | 0.38 | 0.41 | **$`+`$<!-- -->7.1% \[$`+`$<!-- -->2.3, $`+`$<!-- -->11.3\]** |
| Field-goal attempts per 40 | 198 | 1.39 | 1.47 | **$`+`$<!-- -->5.0% \[$`+`$<!-- -->0.3, $`+`$<!-- -->9.4\]** |
| Three-point attempts per 40 | 198 | 0.97 | 1.02 | $`+`$<!-- -->4.8% \[$`-`$<!-- -->1.5, $`+`$<!-- -->10.9\] |
| Free-throw attempts per 40 | 198 | 0.78 | 0.83 | **$`+`$<!-- -->5.0% \[$`+`$<!-- -->0.5, $`+`$<!-- -->9.3\]** |
| Share of attempts from three | 203 | 7.73 | 8.44 | **$`+`$<!-- -->8.5% \[$`+`$<!-- -->1.0, $`+`$<!-- -->15.7\]** |
| Two-point % | 178 | 4.66 | 4.72 | $`+`$<!-- -->1.4% \[$`-`$<!-- -->1.3, $`+`$<!-- -->3.9\] |
| Three-point % | 124 | 3.57 | 3.54 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->5.2, $`+`$<!-- -->3.0\] |
| Free-throw % | 141 | 6.33 | 6.53 | $`+`$<!-- -->3.0% \[$`-`$<!-- -->1.2, $`+`$<!-- -->6.7\] |
|  |  |  |  |  |
| Games played | 294 | 6.19 | 6.06 | $`-`$<!-- -->2.1% \[$`-`$<!-- -->6.4, $`+`$<!-- -->2.2\] |
| Minutes | 294 | 163.4 | 158.4 | $`-`$<!-- -->3.2% \[$`-`$<!-- -->8.9, $`+`$<!-- -->2.5\] |
| Points | 294 | 58.5 | 58.0 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->6.8, $`+`$<!-- -->4.9\] |

International entrants, 2025–26: where later careers help (bold: the interval excludes zero). Entries are the CRPS in the statistic’s own units (lower is better); per-40 rates are scored for players with at least 100 minutes, and shares and percentages, in percentage points, for players with at least 20 attempts. The upper block is how an entrant plays; the lower block is how much he plays, which depends mostly on appearances and minutes, and there the two versions are level within their intervals in this season (all 13 season totals are in the supplementary material). Improvement is the relative reduction in CRPS from the forward-only model to the bidirectional model, with a 95% interval from resampling players; each version is the mixture of its five fits.

</div>

For international entrants, the bidirectional model’s season-minutes CRPS was 163.4. The best baseline, boosted trees, reached 159.8 (paired difference $`-`$<!-- -->3.6, interval $`-`$<!-- -->14.9 to $`+`$<!-- -->7.7), and the forward-only model 158.4. For season points the two versions reached 58.5 and 58.0, against 59.3 for the best baseline.

For international entrants, the bidirectional model’s 90% intervals for season minutes covered 0.92 of players at a mean width of 914 minutes, against 0.94 at 890 for boosted trees. The squared error of the predictive mean matches the predictive variance (dispersion 1.02, where 1 is matched). On average the bidirectional model gave entrants a probability of 0.46 of playing at least 400 minutes, and 0.38 of them did (forward-only model: 0.39). Entrants averaged 111 points, against mean forecasts of 126 and 108.

**How much of three-point percentage is skill.** Among first-year players with at least 20 three-point attempts in 2022–23 and 2023–24 (1,159 players, median 56 attempts, mean 33.3%), the standard deviation of the realized percentage is 7.4 points and that of binomial noise under each player’s own attempts 6.7, which leaves a skill spread of 3.0 points: about a sixth of the observed variance. Among the 91 entrants with at least 20 attempts (median 43) the binomial noise alone exceeds the observed spread. Simulating seasons with the same attempts and this skill spread, a forecast that knew each player’s true probability would reach a skill of 0.09 (0.11 if it also knew his attempts); one that knew half of the skill variance 0.05, and a quarter 0.02. For entrants the skill spread cannot be separated from binomial noise (its estimate reaches zero), so no ceiling can be stated for them; every forecast’s observed skill is near zero. Scored with their own earlier college seasons, the best information that exists, returning players reach 0.03.

</details>

<details>
<summary><b>Season Totals with Known Playing Time</b></summary>

Season totals combine how much a player plays with how he plays. Later careers improve the second (Section 4.2 of the paper), but a total’s forecast is dominated by uncertainty about the first, which depends on the destination’s roster. We supplied four kinds of context to the 2025–26 forecasts of both versions, without refitting: the appearances and minutes each player actually had; each team’s minutes budget of 200 per game, from its final roster (an oracle, since rosters on the forecast date are not in our data); and the minutes or field-goal attempts left for newcomers after the returning players’ 2024–25 totals. The analysis was specified before it was computed. With playing time supplied, production is drawn at the recorded appearances and minutes in each of the five fits, which keep equal weight. This standardizes exposure; conditioning the issued mixture on the recorded role would instead weight each fit by how likely it made that role.

Given actual playing time, the bidirectional model’s totals are clearly better for international entrants (Table 16); for all first-year players the differences are smaller (Table 17). The team budgets leave the gap between the versions where it was. The roster oracle improves the minutes forecasts of both versions, but team totals of forecast minutes ranged from 0.67 to 1.51 times the budget (quartiles 0.87, 0.95, 1.03), and scaling a team’s newcomers together does not place minutes on the right newcomer. The prior-season budgets understate the returning players, who played and shot more than in the season before, and so overstate what is left for newcomers. Playing time is contextual: who else is on the roster, and in what role, decides it.

<div id="tab:contexte">

<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Season total</strong></th>
<th style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>No</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>context</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Playing time</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>known</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Roster minutes</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(oracle)</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Prior-season</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>minutes</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Prior-season</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>shots</strong></td>
</tr>
</tbody>
</table>
</div></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Minutes</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>3.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>9.2, <span class="math inline">+</span>1.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>6.0, <span class="math inline">+</span>4.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.2, <span class="math inline">+</span>2.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Points</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.0, <span class="math inline">+</span>4.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>5.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>11.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>3.9, <span class="math inline">+</span>6.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.1, <span class="math inline">+</span>3.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.1, <span class="math inline">+</span>4.2]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Rebounds</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.1, <span class="math inline">+</span>4.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>7.2%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>1.7, <span class="math inline">+</span>12.0]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.0, <span class="math inline">+</span>5.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.6, <span class="math inline">+</span>4.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Assists</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>6.0, <span class="math inline">+</span>5.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>5.7%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>0.2, <span class="math inline">+</span>10.6]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.5, <span class="math inline">+</span>5.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>6.3, <span class="math inline">+</span>4.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Steals + blocks</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.8, <span class="math inline">+</span>5.2]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>4.6%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>0.1, <span class="math inline">+</span>9.0]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>2.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>2.8, <span class="math inline">+</span>7.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.9%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.5, <span class="math inline">+</span>5.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Turnovers</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>3.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.8, <span class="math inline">+</span>1.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>6.0%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>0.7, <span class="math inline">+</span>11.3]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.4, <span class="math inline">+</span>4.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>3.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.6, <span class="math inline">+</span>1.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Three-point attempts</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.9, <span class="math inline">+</span>4.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>4.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>3.0, <span class="math inline">+</span>11.2]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.6, <span class="math inline">+</span>5.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.6, <span class="math inline">+</span>3.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.7, <span class="math inline">+</span>2.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Three-pointers made</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.0, <span class="math inline">+</span>4.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>6.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.8, <span class="math inline">+</span>12.2]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>6.0, <span class="math inline">+</span>5.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.7, <span class="math inline">+</span>3.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.8, <span class="math inline">+</span>2.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Two-point attempts</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.9, <span class="math inline">+</span>6.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>11.1%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>4.8, <span class="math inline">+</span>17.1]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>3.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>2.3, <span class="math inline">+</span>7.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.4, <span class="math inline">+</span>5.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.6, <span class="math inline">+</span>5.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Two-pointers made</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>2.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.0, <span class="math inline">+</span>7.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>12.9%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>6.7, <span class="math inline">+</span>18.6]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>4.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>9.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>3.8, <span class="math inline">+</span>7.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>2.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>3.8, <span class="math inline">+</span>7.5]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Free-throw attempts</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.3, <span class="math inline">+</span>6.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>3.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.7, <span class="math inline">+</span>7.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>3.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.7, <span class="math inline">+</span>7.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>2.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>3.1, <span class="math inline">+</span>6.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Free throws made</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>5.7, <span class="math inline">+</span>5.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>6.3, <span class="math inline">+</span>5.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>3.4, <span class="math inline">+</span>5.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.6, <span class="math inline">+</span>5.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Field-goal attempts</td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>1.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.8, <span class="math inline">+</span>4.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>4.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.4, <span class="math inline">+</span>9.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>4.7, <span class="math inline">+</span>5.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>8.0, <span class="math inline">+</span>3.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexte">
<table>
<caption>International entrants, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>2.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>7.9, <span class="math inline">+</span>3.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
</tbody>
</table>

</div>

<div id="tab:contexta">

<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Season total</strong></th>
<th style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>No</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>context</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Playing time</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>known</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Roster minutes</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(oracle)</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Prior-season</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>minutes</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Prior-season</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>shots</strong></td>
</tr>
</tbody>
</table>
</div></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Minutes</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.7, <span class="math inline">+</span>0.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>1.5]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>1.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Points</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.1, <span class="math inline">+</span>1.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.9%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>2.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>1.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.8, <span class="math inline">+</span>1.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Rebounds</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.3, <span class="math inline">+</span>1.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.0, <span class="math inline">+</span>3.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>1.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Assists</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.2, <span class="math inline">+</span>1.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>2.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.8, <span class="math inline">+</span>1.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Steals + blocks</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.1, <span class="math inline">+</span>1.2]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.6, <span class="math inline">+</span>0.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.1, <span class="math inline">+</span>2.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Turnovers</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">−</span>0.9%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>2.1, <span class="math inline">+</span>0.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>2.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>1.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>1.5]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Three-point attempts</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.8, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.3, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>1.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Three-pointers made</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.9, <span class="math inline">+</span>1.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.1, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>2.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Two-point attempts</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.2, <span class="math inline">+</span>1.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.2%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.2, <span class="math inline">+</span>2.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.3, <span class="math inline">+</span>1.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.0, <span class="math inline">+</span>1.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Two-pointers made</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.0, <span class="math inline">+</span>1.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>2.0%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>0.5, <span class="math inline">+</span>3.5]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>1.0%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.1, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.8, <span class="math inline">+</span>1.5]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
<tr>
<td style="text-align: left;">Free-throw attempts</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>2.0]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong><span class="math inline">+</span>1.6%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><strong>[<span class="math inline">+</span>0.4, <span class="math inline">+</span>2.9]</strong></span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.9%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.0, <span class="math inline">+</span>1.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>1.6]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Free throws made</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.5%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.8%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.6, <span class="math inline">+</span>2.1]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>1.5]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.3%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.8, <span class="math inline">+</span>1.4]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Field-goal attempts</td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.1%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>1.1, <span class="math inline">+</span>1.3]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.9, <span class="math inline">+</span>1.8]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.6%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.5, <span class="math inline">+</span>1.7]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.4%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.7, <span class="math inline">+</span>1.5]</span></td>
</tr>
</tbody>
</table>
</div></td>
<td style="text-align: center;"><div id="tab:contexta">
<table>
<caption>All first-year players, 2025–26: improvement of the bidirectional over the forward-only model in the CRPS of season totals, by the context supplied (relative change, 95% interval from resampling players; bold: the interval excludes zero). No context: the forecasts of Section 4 of the paper. Playing time known: production drawn at the appearances and minutes each player actually had. Roster minutes: each team’s forecast minutes scaled to 200 per game using its final roster. Prior-season minutes and shots: newcomers scaled to the minutes or shots left after the returning players’ 2024–25 totals.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="math inline">+</span>0.7%</td>
</tr>
<tr>
<td style="text-align: center;"><span>[<span class="math inline">−</span>0.4, <span class="math inline">+</span>1.9]</span></td>
</tr>
</tbody>
</table>
</div></td>
</tr>
</tbody>
</table>

</div>

</details>

<details>
<summary><b>Walk-Forward Results for All First-Year Players</b></summary>

The paper reports its walk-forward results for international entrants, the population it addresses. Figures 5 and 6 add all first-year players, scored on the same seasons by the same fits.

<figure id="fig:app-wf-gain-all" data-latex-placement="!htbp">
<img src="assets/paper/fig_walk_forward_gain_all_gd.png" />
<figcaption>The later-career gain season by season, as in the paper’s figure of the gain by season, with all first-year players added (small hollow marks): log-score gain per player, bidirectional minus forward-only model, with 95% intervals from resampling players. Each season is forecast by models fitted to earlier seasons only.</figcaption>
</figure>

<figure id="fig:app-wf-skill-all" data-latex-placement="!htbp">
<img src="assets/paper/fig_walk_forward_all_gd.png" />
<figcaption>Skill season by season for season minutes and season points, for international entrants and for all first-year players, as in the paper’s figure of skill by season. The thick line is the bidirectional model; the thin line is the best of ridge regression, boosted trees, and a Gaussian process in that season.</figcaption>
</figure>

</details>

<details>
<summary><b>The Players and Team Types of Figure 7 of the paper</b></summary>

The authors chose the four players in Section 5 of the paper to illustrate the forecasts; no rule selected them. Their games, clubs, and dates of birth are those in the data at the forecast date, October 1, 2026, and every forecast uses only games released by then. Suigo’s and Muurinen’s forecasts are for 2026–27; Lukić’s and Joksimović’s are for 2027–28, with age measured on October 1, 2027, the same position relative to the season as for every training example. Each team type pools three real 2026–27 destinations, the teams nearest in standardized distance to a target of prior net rating (85th or 15th percentile) and share of minutes returning (80th or 20th percentile), or to both medians (Table 18). Each team’s complete destination profile is supplied, and seasons are simulated on a common 31-game schedule. In Figure 7 of the paper the prospects are shown at a stronger program, the six teams of the two stronger types pooled. Table 19 gives the median season minutes at each destination.

<div id="tab:teamtypes">

| **Team type** | **Teams (2025–26 net rating, share of minutes returning in 2026–27)** |
|:---|:---|
| Stronger, many back | Belmont ($`+`$<!-- -->10.6, 38%); Yale ($`+`$<!-- -->10.1, 37%); Oklahoma ($`+`$<!-- -->11.8, 38%) |
| Stronger, few back | Northern Iowa ($`+`$<!-- -->9.2, 10%); Akron ($`+`$<!-- -->12.0, 12%); Baylor ($`+`$<!-- -->10.7, 13%) |
| Middle | Appalachian State (-0.2, 23%); New Mexico State (-0.3, 21%); Middle Tennessee State ($`+`$<!-- -->0.2, 25%) |
| Weaker, many back | Norfolk State (-9.3, 38%); Stetson (-10.9, 39%); Holy Cross (-11.1, 39%) |
| Weaker, few back | Stonehill (-10.2, 10%); UMass Lowell (-9.4, 11%); Eastern Illinois (-10.5, 10%) |

The fifteen destinations behind the team types of Figure 7 of the paper.

</div>

<div id="tab:recruitminutes">

<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Player</strong></th>
<th style="text-align: left;"><div id="tab:recruitminutes">
<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Own</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>program</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: left;"><div id="tab:recruitminutes">
<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Stronger,</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>many back</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: left;"><div id="tab:recruitminutes">
<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Stronger,</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>few back</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: left;"><div id="tab:recruitminutes">
<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Middle</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: left;"><div id="tab:recruitminutes">
<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Weaker,</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>many back</strong></td>
</tr>
</tbody>
</table>
</div></th>
<th style="text-align: left;"><div id="tab:recruitminutes">
<table>
<caption>Median season minutes on a 31-game schedule by destination, the bidirectional model with the forward-only version in parentheses, rounded to the nearest 10. Arkansas and Villanova are the programs Muurinen and Suigo joined; the prospects have not chosen one.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Weaker,</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>few back</strong></td>
</tr>
</tbody>
</table>
</div></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Muurinen (2026–27)</td>
<td style="text-align: left;">(250)</td>
<td style="text-align: left;">(390)</td>
<td style="text-align: left;">(410)</td>
<td style="text-align: left;">(480)</td>
<td style="text-align: left;">(560)</td>
<td style="text-align: left;">(590)</td>
</tr>
<tr>
<td style="text-align: left;">Suigo (2026–27)</td>
<td style="text-align: left;">(340)</td>
<td style="text-align: left;">(410)</td>
<td style="text-align: left;">(410)</td>
<td style="text-align: left;">(460)</td>
<td style="text-align: left;">(540)</td>
<td style="text-align: left;">(530)</td>
</tr>
<tr>
<td style="text-align: left;">Lukić (2027–28)</td>
<td style="text-align: left;">–</td>
<td style="text-align: left;">(310)</td>
<td style="text-align: left;">(360)</td>
<td style="text-align: left;">(410)</td>
<td style="text-align: left;">(520)</td>
<td style="text-align: left;">(570)</td>
</tr>
<tr>
<td style="text-align: left;">Joksimović (2027–28)</td>
<td style="text-align: left;">–</td>
<td style="text-align: left;">(120)</td>
<td style="text-align: left;">(150)</td>
<td style="text-align: left;">(210)</td>
<td style="text-align: left;">(320)</td>
<td style="text-align: left;">(420)</td>
</tr>
</tbody>
</table>

</div>

</details>

<details>
<summary><b>The Same Players in College and Abroad</b></summary>

<figure id="fig:app-paired" data-latex-placement="!htbp">
<img src="assets/paper/fig_paired_careers_v22.png" />
<figcaption>The same players, measured in college and then abroad. Each panel is one of the 8 professional leagues with the most former NCAA players (their number in parentheses): points, rebounds, and assists per 40 minutes combined in the league where a player spent the most minutes in the two years after his last college season (at least 200 minutes and ten games there), against his player efficiency rating in that season (at least 200 minutes), with the least-squares line and the correlation (0.26 to 0.45). Built from the data as of October 1, 2026; no model is involved. The association shows that later careers carry information about college performance; it does not show that the information helps forecast incoming players.</figcaption>
</figure>

</details>

<details>
<summary><b>The 2025–26 Test of an Earlier Configuration</b></summary>

Before the data rebuild and the final configuration, an earlier configuration was tested on 2025–26 under a protocol written before scoring. The test is kept here as recorded.

The 2025–26 season was the test season. Its protocol was written on September 29, 2026, after the season had been played and before any model was scored on it. It fixed the data, the two versions, the cohorts, the score, and a primary and a replication fit, and each fit was scored once. The primary cohort is the 307 first-year players with international, national-team, or showcase games; the 266 international entrants are a secondary cohort (Table 20). On the primary fit the gain is positive with an interval that includes zero. On the replication fit the interval lies above zero. We read the test as consistent with the validation results and less decisive than them.

<div id="tab:test">

| **Cohort** | **Players** | **Primary fit** | **Replication fit** | **Average of the two** |
|:---|---:|---:|---:|---:|
| Primary: international, national-team, or showcase history | 307 | $`+0.26\ [-0.12,+0.64]`$ | $`+0.52\ [+0.16,+0.88]`$ | $`+0.39\ [+0.10,+0.68]`$ |
| Secondary: international entrants | 266 | $`+0.27\ [-0.14,+0.68]`$ | $`+0.56\ [+0.17,+0.95]`$ | $`+0.42\ [+0.10,+0.73]`$ |

The 2025–26 test: later-career gain in log score per player. The test protocol, written before scoring, named the cohorts and the primary and replication fits; averaging the two fits was adopted after both had been scored.

</div>

Three things separate the test from the validation comparisons. It evaluates an earlier configuration (Table 2). Its forward-only model standardized its inputs with the same statistics as the bidirectional model, computed over a sample of game box scores of which about 15% were later non-NCAA games that the forward-only model excluded from its inputs; none came from the scored season or from the held-out entrants. And its population differs: the data build of the time lacked most entrants who went on to play no games, so 3 of its 266 entrants have zero-game seasons, against 30 of the 294 with linked outcomes in the current build; the other 27 are roster rows added to the data after the test was scored. The smaller gain coincides with a larger direct training sample and a different entrant population; these comparisons do not distinguish their contributions. The 2025–26 outcomes have since been used in later analyses, including the final model’s results in Section 4 of the paper.

</details>
<!-- END paper supplement -->

## People

Aaron John Danielson (Department of Computer Science, The University of Texas at Austin), Denis Beausoleil, Hasan Alanam, Nathan Lukovnikov.
Contact: aaron.danielson@austin.utexas.edu

<details>
<summary><b>How to cite</b></summary>

```bibtex
@misc{danielson2026futureprovespast,
  title        = {Future Proves Past: Learning Backward to Forecast International {NCAA} Recruits},
  author       = {Danielson, Aaron John and Beausoleil, Denis and Alanam, Hasan and Lukovnikov, Nathan},
  year         = {2026},
  howpublished = {\url{https://github.com/aaronjdanielson/future_proves_past}},
  note         = {Code, data and saved models}
}
```

</details>
