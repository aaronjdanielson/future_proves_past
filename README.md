# Future Proves Past

**Forecasting the first NCAA season of international basketball recruits**

Villanova's Luigi Suigo arrived with 74 tracked games, including Italy's Serie A. Arkansas's Miikka Muurinen had 41, including EuroLeague games and EuroBasket 2025. Which freshman would you give the better chance of playing 400 minutes?

Our final model says Muurinen, 50% to 44%. Training it with the overseas careers of former NCAA players barely moves either number: without those careers it says 49% to 43%. **What the careers change is how the model expects each of them to play.** Suigo's forecast scoring rate rises from 11.1 to 12.5 points per 40 minutes, and his usage from 14.5% to 16.7%. Muurinen's share of shots taken from three rises from 37% to 49%.

![Suigo and Muurinen: chance of 400 minutes, points per 40, usage, share of shots from three, rebounds and assists per 40, without and with later careers in training. The 400-minute chances move by one to two points; Suigo's scoring rate and usage and Muurinen's three-point share move most.](assets/how_they_play.png)

## Whose role grows when later careers enter?

The 18 best-known international arrivals were listed before any forecast was made, and the chart shows every one of them. With later careers in training, the model raises projected usage for **16** of them and lowers the chance of 400 minutes for **13**. For **11**, both happen: the model is more cautious about how often they will play and expects them to take a larger share of the offense when they do.

![Change in the chance of 400 minutes against change in projected usage for every named international freshman of 2026–27.](assets/role_and_usage.png)

Across all 282 freshmen in the issue, the 400-minute chance moves by more than 30 points for 13 players: 10 down and 3 up. [Paired forecasts for all 282](replication/readme/forecast_changes_2027.csv) · [The 18 named recruits](replication/readme/role_and_usage_2027.csv) · [Named-player list](data/forecast_2027_players.csv)

## How much of the model's accuracy fits in a scouting rule?

A staff cannot run a neural network in a film room, so the conference paper distils the model into a rule that can be applied by hand. For each player in a teaching sample, the model forecasts a per-40 rate at a common destination and a 20-minute role, averaged over its five fits. The rule is fitted to those forecasts. It uses the player's league, his rate abroad relative to typical players at his position, and his age. Club players who never came to college can help teach it, because the model supplies the target. The paper gives the rule as Equation 5.2 and the estimator in Appendix D.

Tested forward on 115 entrant seasons from 2018–19 to 2024–25, reading a scoring rate abroad as the college rate missed by **4.57** points per 40 minutes on average. The model missed by **2.23** and the rule by **2.83**, keeping 74% of the model's gain. The rule keeps 36% for rebounds, 79% for assists and 77% for three-point attempts. A second rule, fitted directly to paired careers (Equation 5.1), does as well: 2.78 for scoring.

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

In a walk-forward test over 14 seasons, 2012–13 to 2025–26, each season was forecast by models fitted to earlier seasons only. The model trained with later careers gave the seasons 2,039 entrants actually played **1.5 times the probability** the forward-only version gave them (geometric mean; 95% interval 1.35 to 1.60). It did better in 13 of the 14 seasons, with an interval above zero in 11.

![The later-career gain season by season, with the direct examples available to training.](assets/fig_walk_forward_gain_gd.png)

It lowered the forecast error (CRPS) on all 25 statistics we score, with intervals excluding zero on 23, including season minutes (4.7%) and season points (5.1%). Against standard models refitted every season (ridge regression, boosted trees and a Gaussian process), it was ahead of the best of the three in 52 of 56 season comparisons. The most recent season, 2025–26, shows which part of the gain is robust: the clearest gains were in per-40 rebounds, assists and three-point attempts and in shot mix (6 to 10%), while season minutes and points were level with the forward-only version that year.

<details>
<summary>The gain by statistic, and season by season against the standard models</summary>

![Skill by statistic for international entrants, without and with later careers in training.](assets/fig_skill_gain_gd.png)

![Skill season by season for season minutes and points: the model against the best of three standard models in each season.](assets/fig_walk_forward_gd.png)

</details>

## Forecasts for 2026–27

The final model's forecasts cover every 2026–27 freshman with at least one tracked pre-college game: **282 players**, 220 of them international. By history: 141 club and national team, 47 club only, 69 national team only, 25 US showcase only.

The inputs were frozen on 1 October 2026, before the season; no 2026–27 game enters them. The forecasts were issued on 24 November 2026 from five fits of each version and will be scored when the season ends in March 2027. The issues of 10 and 17 November, from earlier configurations, are kept as the record.

<details>
<summary>The conference paper's example: two recruits with the same scoring line abroad</summary>

![Two 2026–27 recruits chosen by a rule fixed in advance, at their own destinations and at five real destination profiles: season minutes and per-40 production.](assets/fig_recruits_2027.png)

</details>

[All 282 forecasts](replication/readme/forecasts_2026_27/FORECASTS_2026_27_V21K5L_pooled.md) · [With and without later careers](replication/readme/forecasts_2026_27/FORECASTS_2026_27_V21K5L_pooled_WITH_WITHOUT.md) · [Rates per 40 minutes](replication/readme/forecasts_2026_27/FORECAST_RATES_2026_27_V21K5L_pooled.md) · [Cohort list](data/forecast_2027_cohort.csv)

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

[Model code](fpp/model) · [Training and scoring code](fpp/experiments) · [Replication files](replication) · [Supplementary material](#supplementary-material-for-the-conference-paper)

<!-- BEGIN paper supplement (written by conference_paper/scripts/supplement_to_readme.py; do not edit by hand) -->
## Supplementary material for the conference paper

Material moved out of the paper's appendices, verbatim. References to tables, figures and equations of the paper carry the paper's numbers.

<details>
<summary><b>Inputs at the Forecast Date and Every Fit Used</b></summary>

An audit of the inputs, made for this paper, classified each by what it describes and whether it was available on 1 October of the season forecast (Table 1).

<div id="tab:inputs">

| **Input** | **What it describes** | **Available at the cutoff?** |
|:---|:---|:---|
| The player’s game records | Games played before 1 October | Yes, taking a record to be released the day after the game |
| Opponent and team strength on those games | The final rating of the game’s season | Yes; when that season ends after the cutoff, the prior season’s value or none |
| Destination rating, pace, style, games | The team’s previous season | Yes |
| Destination returning roster | Previous-season production of players on the season’s roster | The statistics, yes; the roster is the final one historically and the preseason one for 2026–27 |
| Schedule length | Games the team played, tournaments and postseason included | No: realized in historical scores, the previous season’s count for 2026–27. A likelihood condition in the neural model; an input of the baselines |
| Eligibility class | The provider’s class label for the season | Not read by the model: redshirt and ineligible labels are assigned in hindsight |
| Conference, role, seasons completed | Membership and earlier roster history | Yes, given the roster |
| Age, size, position, recruiting rank | A current snapshot | Taken as stable; snapshot dates are not recorded |
| Normalization | Training records through 30 September | Yes |

Inputs and their availability at the forecast cutoff.

</div>

Table 2 lists every fit used in this paper: the season it scores, its role, the seasons it was trained on, and the season it stopped on.

<div id="tab:chronology">

| **Season scored** | **Role** | **Trained through** | **Early stopping** | **Fits per version** |
|:---|:---|:---|:---|---:|
| 2021–22 | validation | 2019–20 | 2020–21 | 4, averaged |
| 2022–23 | validation | 2020–21 | 2021–22 | 4, averaged |
| 2022–23 | validation, one-season gap | 2019–20 | 2020–21 | 2, mixed |
| 2023–24 | validation, one-season gap | 2020–21 | 2021–22 | 2, mixed |
| 2025–26 | test | 2023–24 | 2024–25 | 2, separately |
| 2026–27 | issued forecasts | 2024–25 and half of 2025–26 | other half of 2025–26 | 2, mixed |

Chronology of the fits. Each row holds for both versions. In the rows with a one-season gap, the season between the early-stopping season and the scored season is read only as history, which is the horizon of an issued forecast. These rows are the first two fits of the row above them, scored one season later. The 2025–26 test was scored on 29 September 2026 with an earlier configuration: an earlier data build, without the inputs added since (the player’s origin category, the destination’s returning roster and style, and a fill for missing recruiting ranks), and with shorter training. It is not rescored. The validation fits do not read the data provider’s eligibility class; the 2025–26 test and the issued 2026–27 forecasts come from earlier configurations that did (Appendix “Inputs at the Forecast Date and Every Fit Used”).

</div>

**The eligibility class.** The provider’s label for a redshirt season is assigned after the fact. In each season through 2024–25 about 200 to 250 first-year players carry it, three quarters of whom played no games; in 2025–26, five of 1,746 first-year players carry it although 271 played no games, and the 2026–27 rosters have none. An earlier version of the model read the class and learned the association: its mean probability that a labelled first-year player appears was 0.2 to 0.5, against 0.95 or more for the rest. Every validation fit in this paper was refitted without the field. The later-career gain is unchanged in kind: $`1.35\ [0.78,1.92]`$ and $`1.23\ [0.64,1.82]`$ in the four-seed fits, against 1.17 and 0.92 for the fits that read the label, and $`0.78\ [0.41,1.15]`$ in the two-seed ensembles, against 0.95. The 2025–26 test (one labelled entrant) and the issued 2026–27 forecasts (none) come from the earlier configuration; there the label carries no hindsight, and a model trained with it gives an unlabelled first-year player about a 0.95 chance of appearing.

**Cohorts.** A unit is a roster row, so a first season with no appearances is part of the population and is scored through the model’s hurdle. Of the 2,569 entrants, seven had first seasons cancelled in 2020–21, and 184 more lack reliably linked outcomes and are excluded from training and scoring; 2,378 remain, 218 of them with no appearances.

</details>

<details>
<summary><b>Further Diagnostics of Shooting</b></summary>

**The college three-point line.** In the outcomes alone, entrants shot $`1.2\ [0.6,1.8]`$ points above other first-year players from 2010–11 to 2018–19, when the college line (20 ft 9 in) was shorter than the international line (6.75 m), and $`0.6\ [0.0,1.2]`$ below them from 2019–20, when the college line moved to that distance; the change is $`1.8\ [0.9,2.6]`$ points. This is consistent with a changing translation relationship and cannot distinguish the line change from changes in recruiting composition or roles.

**A volume-aware shooting law.** Because makes are generated after attempts, the law of makes given attempts may depend on the attempts. We let the make probability move on the logit scale by $`\gamma_h[\log(1+A)-c_h]`$ for shot type $`h`$, kept the concentration, and estimated the three $`\gamma_h`$ with the network in both versions, on the same folds and seeds as the two-seed ensembles. The estimates were the same in all eight fits: about 0.09 for twos, 0.20 for threes and 0.18 for free throws. Three-point skill for entrants rose from $`-0.04`$ to 0.00, and the joint log score of all first-year players by $`0.075\ [0.055,0.096]`$ nats. But with attempts simulated, season makes were not better: the CRPS of three-pointers made changed by $`+0.03\ [-0.13,0.18]`$ for entrants and by $`+0.05\ [0.02,0.08]`$ for all first-year players, and for entrants the comparison was not decisive either way. The criterion fixed before the fits required all three conditions, so the revision was not adopted.

**An empirical-Bayes shooting summary.** We also tested an empirical-Bayes summary of each history channel’s makes and attempts, a sufficient-statistic form of the Rao–Blackwellized shooting percentages of \[dalygrafstein2019\]. Added to an earlier configuration it lowered the 2025–26 CRPS of three-point percentage by 2.0% for all first-year players and 3.9% for entrants, both intervals excluding zero. It summarizes only players with tracked games. On top of the final model it did not improve first-year players as a whole on the 2024–25 validation season ($`-0.5\%`$), so the rule fixed in advance did not adopt it; for the 69 players there with tracked games its estimated gain was positive but not distinguishable from zero ($`+0.8\%`$).

</details>

<details>
<summary><b>A Scorecard Distilled from the Model’s Playing-Time Forecasts</b></summary>

Can the forecast be written as a rule a staff could apply by hand? We taught a twelve-input scorecard to reproduce the model’s expected minutes, a form of distillation \[hinton2015\]. Its inputs are age, position, club experience and league strength, national-team games, recency, the destination’s prior rating and returning minutes, and whether the player has a national recruiting rank. It was taught on the model’s forecasts for the 199 entrants of 2021–22 and 2022–23 and scored on the 135 entrants of 2023–24 (Appendix “A Scorecard Distilled from the Model’s Playing-Time Forecasts”).

Let $`\bar m_i=\mathbb E_{p_{\text{forecast}}}[M_i\mid X_i,S_i]`$ be the model’s expected season minutes for entrant $`i`$, the mean of its simulated seasons, and let $`\boldsymbol z_i\in\{0,1\}^{q}`$ code the levels of the twelve inputs, with one base level per input dropped ($`q=28`$). The scorecard is $`\hat m(\boldsymbol z)=\hat w_0+\hat{\boldsymbol w}^\top\boldsymbol z`$, with
``` math
(\hat w_0,\hat{\boldsymbol w})=\arg\min_{w_0,\boldsymbol w}\ \sum_{i\in\mathcal D}\bigl(\bar m_i-w_0-\boldsymbol w^\top\boldsymbol z_i\bigr)^2+\alpha\lVert\boldsymbol w\rVert_2^2,
```
where $`\mathcal D`$ is the teaching set and $`\alpha`$ is chosen by cross-validation within it. The student learns the teacher’s forecast rather than the realized seasons; fitted to realized minutes instead, the same rule replaces $`\bar m_i`$ by $`m_i`$. We measure fidelity as the correlation between $`\hat m(\boldsymbol z_i)`$ and $`\bar m_i`$ on a season outside $`\mathcal D`$, and accuracy as the error of $`\hat m(\boldsymbol z_i)`$ against realized minutes.

As a predictor the scorecard is useful. Its root mean squared error for season minutes was 235, against 226 for the full model and 281 for the mean of earlier entrants. The same scorecard fitted to those 199 players’ realized minutes scored 248, and the paired comparison favours teaching it with the model’s forecasts. Fitted to the realized seasons of all 1,788 earlier entrants it scored 238: the taught scorecard achieved a similar point estimate to one fitted to a substantially larger historical sample, and their difference was uncertain. As an explanation of the model the scorecard is imperfect. On seasons it was not taught on, its expected minutes correlate 0.57 with the model’s and differ from them by 106 minutes on average, and five of its 28 entries change sign from one teaching set to another. An earlier, narrower rule that read only the pre-college record approximated the forecasts less well (correlation 0.26 to 0.35); it is documented in the project repository.

**Fidelity.** Taught on the model’s forecasts for the entrants of three seasons and compared with its forecasts for the fourth, its correlation with the model’s expected minutes was 0.71, 0.62, 0.53, and 0.52 (pooled $`0.57\ [0.51,0.62]`$); a depth-three tree reached 0.37 and boosted trees on the same inputs 0.55. The teacher’s forecasts include the hindsight eligibility label, which the scorecard does not read. Table 3 gives the scorecard.

<div id="tab:scorecard">

| **Input** | **Base level** | **Other levels: minutes added (range across four teaching sets)** |
|:---|:---|:---|
| Recruiting rank | unranked | ranked $`+176`$ ($`+149`$ to $`+214`$) |
| Age | –21 | over 21 $`+69`$ ($`+55`$ to $`+71`$); under 19.5 $`-4`$ ($`-8`$ to $`+3`$)$`^\dagger`$; unknown $`-36`$ ($`-38`$ to $`-25`$) |
| Returning minutes | –60% | over 60% $`-54`$ ($`-76`$ to $`-29`$); under 35% $`+47`$ ($`+33`$ to $`+60`$); unknown $`+24`$ ($`+20`$ to $`+24`$) |
| Position | forward | center $`-33`$ ($`-39`$ to $`-26`$); guard $`+42`$ ($`+37`$ to $`+51`$); unknown $`+56`$ ($`+46`$ to $`+64`$) |
| League strength | $`-4.75`$ to $`-3`$ | below $`-`$<!-- -->4.75 $`-34`$ ($`-36`$ to $`-27`$); unknown $`-13`$ ($`-20`$ to $`-7`$); $`-`$<!-- -->3 or above $`+30`$ ($`-7`$ to $`+35`$)$`^\dagger`$ |
| Last game | within 200 days | longer ago $`-53`$ ($`-61`$ to $`-37`$) |
| Destination net rating | –10 | above 10 $`+7`$ ($`-1`$ to $`+30`$)$`^\dagger`$; below 0 $`+45`$ ($`+34`$ to $`+62`$); unknown $`+24`$ ($`+20`$ to $`+24`$) |
| Club minutes per game | –22 | over 22 $`+36`$ ($`+33`$ to $`+45`$); under 12 $`+0`$ ($`-6`$ to $`+5`$)$`^\dagger`$ |
| National team | none | any game $`+34`$ ($`+16`$ to $`+53`$) |
| Club points per 40 | –17 | over 17 $`+18`$ ($`+10`$ to $`+32`$); under 100 club minutes $`+9`$ ($`+2`$ to $`+32`$); under 12 $`-14`$ ($`-27`$ to $`+27`$)$`^\dagger`$ |
| Competition | mostly senior | mostly youth $`+28`$ ($`+15`$ to $`+31`$) |
| Club games | –29 | or more $`+28`$ ($`+10`$ to $`+34`$) |

The scorecard taught on the model’s forecasts for 600 entrants of four seasons: expected season minutes are 167 at the base levels plus the entries that apply. League strength is on the scale of the tables’ cross-league rating. A dagger marks an entry whose sign changes across teaching sets. A player with no club games receives a further 75 minutes through three inputs that share that level.

</div>

</details>

<details>
<summary><b>Destination Profiles</b></summary>

For each scored season the fifteen profiles are the three real teams nearest, in standardized distance, to each of five targets: prior net rating at its 85th or 15th percentile crossed with returning minutes share at its 80th or 20th, and both medians. A scenario replaces every destination input and the conference with that team’s. All 20 fitted models (five per version and season) reproduced their saved forecasts for the whole season exactly before any scenario was run. Expected minutes come from 200 simulated seasons per fit with common random numbers; Monte Carlo standard errors of the contrasts are below one minute. By season, the weaker-minus-stronger contrast is $`117\ [110,124]`$ with later careers and $`108\ [102,114]`$ without in 2022–23, and $`148\ [140,156]`$ with later careers and $`126\ [121,132]`$ without in 2023–24; the few-minus-many returning contrast is $`52\ [49,57]`$ with later careers and $`61\ [57,65]`$ without in 2022–23, and $`68\ [65,72]`$ with later careers and $`78\ [74,81]`$ without in 2023–24. The criterion fixed in advance for saying that later-career training changes a contrast was an interval for the difference that excludes zero in the two-season average together with the same sign in both seasons and in every fit; no contrast met it.

<figure id="fig:destination" data-latex-placement="!htbp">
<img src="conference_paper/figures/fig_destination.png" />
<figcaption>The same entrants at different destinations. Mean expected season minutes of each season’s international entrants when the complete profile of a real team is supplied as the destination: three teams near each of five targets defined by prior net rating (stronger or weaker) and the share of minutes returning (many or few back). Large markers are category means and small dots single teams. Each version of the model is the equal mixture of five fits, with 200 simulated seasons per fit.</figcaption>
</figure>

</details>

<details>
<summary><b>League Factors and Paired Careers in Both Directions</b></summary>

**The translation card in both directions.** What does a line abroad become in college? Table 4 answers from paired careers in both directions: 183 entrants with at least 200 minutes in club or youth games before college and 200 in their first NCAA season, and 5,731 former NCAA players with at least 200 minutes in their last college season and in their first season abroad. The factor is the players’ mean NCAA rate divided by their mean international rate. The slope says how much of a difference between two players’ international rates appears in their NCAA rates.

<div id="tab:card">

<table>
<caption>A translation card from paired careers, NCAA seasons 2011–12 to 2024–25. Entrants: the pre-college club or youth record against the first NCAA season. Later careers: the last NCAA season against the first season abroad. League tiers use the tables’ cross-league strength rating. Shot usage is the player’s field-goal attempts divided by his team’s attempts during his minutes; for the shares and percentages the factor is the ratio of the players’ mean values. Intervals are 95%, from resampling players. The card describes players who made each move; later careers are older players under different selection [calvo2026].</caption>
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

#### The rule in detail.

Figure 2 draws the simplest version of Equation 5.1 of the paper, one factor for every entrant, on the entrants themselves.

<figure id="fig:rule" data-latex-placement="!htbp">
<img src="conference_paper/figures/fig_rule.png" />
<figcaption>The translation rule on the entrants themselves. Each dot is one of the 183 entrants: his rate per 40 minutes abroad before college against his rate in his first college season. The dashed line marks equal rates. The solid line is the rule with one factor for all entrants, printed above each panel. A flatter line means that less of a player’s distance from typical carries over: least for points, most for three-point attempts.</figcaption>
</figure>

Each number comes from the data that can support it. League factors come from the 5,731 later careers: a league’s factor is shrunk toward that of clubs of similar strength, multiplied by an offset that aligns later careers with entrants (0.97 for points), and updated with the league’s own entrants where it has any. The carry-over share and the position and age terms come from the 183 entrants of all leagues. A term is printed only if rules that contain it, built from pairs completed before each season from 2018–19 to 2024–25, were at least as accurate for that season’s entrants as one factor applied to every entrant. League, position, and age terms passed for points and rebounds, league and position for three-point attempts, and the league term alone for assists. Table 10 of the paper gives the constants. Figure 3 ranks every league for points, and Table 5 lists the factor $`F`$ for every league with at least 40 later-career pairs or 12 entrant pairs; a league is the competition in which the player logged the most minutes on the international side of the pair.

<figure id="fig:leagues" data-latex-placement="!htbp">
<img src="conference_paper/figures/fig_leagues.png" />
<figcaption>What a point abroad is worth in college: the league factor <span class="math inline"><em>F</em></span> for points per 40 minutes in each of the 57 leagues with enough pairs, with 95% intervals. Purple: the factor rests on players who left college for the league. Green: it is also updated with three or more of the league’s own entrants. At 1.0, a point per 40 minutes abroad counts as a point in college before the carry-over adjustment of Equation 5.1 of the paper.</figcaption>
</figure>

#### What the league, position, and age terms add.

One factor for all entrants already brings the scoring error to 2.82; the league, position, and age terms take it to 2.78, a further step of 0.04 that 115 entrant seasons cannot separate from zero (95% interval from 0.27 lower to 0.19 higher). The league factors themselves are estimated precisely, because 5,731 later careers stand behind them, and they hold up on players they were not fitted to: across 2,883 later-career pairs of 2018–19 to 2024–25, a league’s own factor described the players as well as the factor of its strength tier for points and three-point attempts, and better for rebounds (by 0.05 per 40 minutes $`[0.03,0.07]`$) and assists (by 0.013 $`[0.001,0.026]`$). A staff knows a player’s league and does not have a cross-league strength rating; the league’s name serves as well. With every entrant of a league held out, the rule built on its later careers (3.0 points per 40 minutes) did about as well as the factor of the league’s strength tier (3.0) and one factor pooled over all entrants (2.8); neither difference is distinguishable from zero (115 entrants). With one earlier entrant, the difference for assists (0.59 against 0.85) was not distinguishable from zero.

#### Scope.

A factor for a league of strong clubs rests mainly on players who left college for that league (76 for the Liga ACB, and 1 entrant from it). They are older, and their roles abroad shape the factor: it is 0.75 for China’s CBA, where these players averaged 26 points per 40 minutes. The position and age terms are shared by all leagues. Rules fitted to one cell alone, such as ACB guards under 20, are the natural next step, using the model’s forecasts for the club records of players who never entered.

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

</details>

<details>
<summary><b>Results by statistic: all first-year players, baselines, and calibration</b></summary>

The final model, five fits per version mixed, 2025–26. The baselines are refitted on every season before 2025–26 and read the same static inputs plus lower-division season lines and international season totals.

<div id="tab:testtotals">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Improvement \[95% interval\]** |
|:---|---:|---:|---:|---:|
| Games played | 294 | 6.04 | 5.90 | $`-`$<!-- -->2.4% \[$`-`$<!-- -->6.1, $`+`$<!-- -->1.4\] |
| Minutes | 294 | 156.6 | 151.7 | $`-`$<!-- -->3.2% \[$`-`$<!-- -->8.0, $`+`$<!-- -->1.7\] |
| Points | 294 | 56.6 | 55.4 | $`-`$<!-- -->2.2% \[$`-`$<!-- -->7.4, $`+`$<!-- -->3.0\] |
| Rebounds | 294 | 27.3 | 26.5 | $`-`$<!-- -->2.8% \[$`-`$<!-- -->8.0, $`+`$<!-- -->2.5\] |
| Assists | 294 | 11.9 | 11.9 | $`+`$<!-- -->0.0% \[$`-`$<!-- -->5.9, $`+`$<!-- -->5.8\] |
| Steals + blocks | 294 | 7.97 | 7.79 | $`-`$<!-- -->2.2% \[$`-`$<!-- -->7.4, $`+`$<!-- -->2.9\] |
| Turnovers | 294 | 9.87 | 9.48 | $`-`$<!-- -->4.2% \[$`-`$<!-- -->9.5, $`+`$<!-- -->1.2\] |
| Three-point attempts | 294 | 19.0 | 19.0 | $`+`$<!-- -->0.3% \[$`-`$<!-- -->5.1, $`+`$<!-- -->5.5\] |
| Three-pointers made | 294 | 6.49 | 6.52 | $`+`$<!-- -->0.5% \[$`-`$<!-- -->5.1, $`+`$<!-- -->5.9\] |
| Two-point attempts | 294 | 27.0 | 26.6 | $`-`$<!-- -->1.3% \[$`-`$<!-- -->7.0, $`+`$<!-- -->4.3\] |
| Two-pointers made | 294 | 14.4 | 14.3 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->6.5, $`+`$<!-- -->4.9\] |
| Free-throw attempts | 294 | 16.0 | 15.7 | $`-`$<!-- -->1.8% \[$`-`$<!-- -->7.0, $`+`$<!-- -->3.3\] |
| Free throws made | 294 | 11.5 | 11.3 | $`-`$<!-- -->1.6% \[$`-`$<!-- -->6.9, $`+`$<!-- -->3.5\] |

International entrants, 2025–26: season totals, all 13. Entries are the CRPS in the statistic’s own units (lower is better). Improvement is the relative reduction in CRPS from the forward-only model to the bidirectional model, with a 95% interval from resampling players; each version is the mixture of its five fits.

</div>

<div id="tab:testall">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Improvement \[95% interval\]** |
|:---|---:|---:|---:|---:|
| Points per 40 | 1,071 | 2.24 | 2.25 | $`+`$<!-- -->0.5% \[$`-`$<!-- -->0.6, $`+`$<!-- -->1.7\] |
| Rebounds per 40 | 1,071 | 0.92 | 0.93 | $`+`$<!-- -->1.0% \[$`-`$<!-- -->0.4, $`+`$<!-- -->2.4\] |
| Assists per 40 | 1,071 | 0.62 | 0.63 | $`+`$<!-- -->2.1% \[$`+`$<!-- -->0.8, $`+`$<!-- -->3.4\] |
| Steals + blocks per 40 | 1,071 | 0.44 | 0.45 | $`+`$<!-- -->0.4% \[$`-`$<!-- -->0.7, $`+`$<!-- -->1.4\] |
| Turnovers per 40 | 1,071 | 0.45 | 0.45 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.4, $`+`$<!-- -->1.2\] |
| Field-goal attempts per 40 | 1,071 | 1.60 | 1.61 | $`+`$<!-- -->0.8% \[$`-`$<!-- -->0.3, $`+`$<!-- -->1.9\] |
| Three-point attempts per 40 | 1,071 | 1.11 | 1.11 | $`-`$<!-- -->0.0% \[$`-`$<!-- -->1.5, $`+`$<!-- -->1.3\] |
| Free-throw attempts per 40 | 1,071 | 0.92 | 0.92 | $`+`$<!-- -->0.4% \[$`-`$<!-- -->0.7, $`+`$<!-- -->1.5\] |
| Share of attempts from three | 1,089 | 8.88 | 8.86 | $`-`$<!-- -->0.3% \[$`-`$<!-- -->2.0, $`+`$<!-- -->1.4\] |
| Two-point % | 956 | 4.62 | 4.64 | $`+`$<!-- -->0.4% \[$`-`$<!-- -->0.5, $`+`$<!-- -->1.3\] |
| Three-point % | 743 | 3.82 | 3.81 | $`-`$<!-- -->0.4% \[$`-`$<!-- -->1.5, $`+`$<!-- -->0.7\] |
| Free-throw % | 773 | 5.86 | 5.85 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.5, $`+`$<!-- -->1.3\] |
| Games played | 1,748 | 6.16 | 6.11 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->1.6, $`+`$<!-- -->0.1\] |
| Minutes | 1,748 | 154.6 | 153.5 | $`-`$<!-- -->0.7% \[$`-`$<!-- -->1.8, $`+`$<!-- -->0.4\] |
| Points | 1,748 | 59.7 | 59.4 | $`-`$<!-- -->0.4% \[$`-`$<!-- -->1.5, $`+`$<!-- -->0.8\] |
| Rebounds | 1,748 | 24.6 | 24.4 | $`-`$<!-- -->0.9% \[$`-`$<!-- -->2.2, $`+`$<!-- -->0.3\] |
| Assists | 1,748 | 11.9 | 11.9 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.4, $`+`$<!-- -->1.2\] |
| Steals + blocks | 1,748 | 8.20 | 8.14 | $`-`$<!-- -->0.8% \[$`-`$<!-- -->1.9, $`+`$<!-- -->0.3\] |
| Turnovers | 1,748 | 9.17 | 9.04 | $`-`$<!-- -->1.4% \[$`-`$<!-- -->2.6, $`-`$<!-- -->0.2\] |
| Three-point attempts | 1,748 | 19.7 | 19.7 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.3, $`+`$<!-- -->1.0\] |
| Three-pointers made | 1,748 | 6.92 | 6.91 | $`-`$<!-- -->0.1% \[$`-`$<!-- -->1.3, $`+`$<!-- -->1.0\] |
| Two-point attempts | 1,748 | 28.8 | 28.7 | $`-`$<!-- -->0.4% \[$`-`$<!-- -->1.7, $`+`$<!-- -->0.9\] |
| Two-pointers made | 1,748 | 15.1 | 15.1 | $`-`$<!-- -->0.3% \[$`-`$<!-- -->1.5, $`+`$<!-- -->1.0\] |
| Free-throw attempts | 1,748 | 17.0 | 17.0 | $`-`$<!-- -->0.4% \[$`-`$<!-- -->1.6, $`+`$<!-- -->0.7\] |
| Free throws made | 1,748 | 12.5 | 12.4 | $`-`$<!-- -->0.4% \[$`-`$<!-- -->1.6, $`+`$<!-- -->0.7\] |

All first-year players, 2025–26: every statistic. Entries are the CRPS in the statistic’s own units (lower is better); thresholds as in Table 3 of the paper. Improvement is the relative reduction in CRPS from the forward-only model to the bidirectional model, with a 95% interval from resampling players; each version is the mixture of its five fits.

</div>

<div id="tab:testbasee">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Ridge** | **Boosted trees** | **Gaussian process** |
|:---|---:|---:|---:|---:|---:|---:|
| Points per 40 | 198 | **1.93** | 1.96 | 2.08 | 2.04 | 2.01 |
| Rebounds per 40 | 198 | **0.91** | 0.97 | 1.07 | 1.02 | 1.01 |
| Assists per 40 | 198 | **0.55** | 0.60 | 0.66 | 0.64 | 0.61 |
| Steals + blocks per 40 | 198 | **0.39** | 0.40 | 0.46 | 0.45 | 0.46 |
| Turnovers per 40 | 198 | **0.39** | 0.40 | 0.47 | 0.45 | 0.44 |
| Field-goal attempts per 40 | 198 | **1.39** | 1.42 | 1.50 | 1.53 | 1.47 |
| Three-point attempts per 40 | 198 | **0.96** | 1.04 | 1.27 | 1.30 | 1.23 |
| Free-throw attempts per 40 | 198 | **0.80** | 0.81 | 0.95 | 0.87 | 0.88 |
| Share of attempts from three | 203 | **7.67** | 8.53 | 11.2 | 11.0 | 10.5 |
| Two-point % | 178 | **4.59** | 4.68 | 4.84 | 4.68 | 4.64 |
| Three-point % | 124 | 3.54 | 3.57 | 3.87 | 3.55 | **3.49** |
| Free-throw % | 141 | 6.32 | 6.69 | 6.88 | 6.47 | **6.31** |
| Games played | 294 | 6.04 | **5.90** | 6.97 | 6.66 | 6.80 |
| Minutes | 294 | 156.6 | **151.7** | 170.9 | 159.8 | 167.1 |
| Points | 294 | 56.6 | **55.4** | 60.9 | 59.3 | 59.7 |
| Rebounds | 294 | 27.3 | **26.5** | 29.9 | 28.7 | 29.2 |
| Assists | 294 | **11.9** | 11.9 | 13.4 | 12.9 | 13.2 |
| Steals + blocks | 294 | 7.97 | **7.79** | 8.96 | 8.71 | 8.88 |
| Turnovers | 294 | 9.87 | **9.48** | 11.0 | 10.6 | 10.5 |
| Three-point attempts | 294 | **19.0** | 19.0 | 20.3 | 19.4 | 19.9 |
| Three-pointers made | 294 | **6.49** | 6.52 | 6.87 | 6.72 | 6.70 |
| Two-point attempts | 294 | 27.0 | **26.6** | 30.4 | 29.2 | 29.4 |
| Two-pointers made | 294 | 14.4 | **14.3** | 16.0 | 15.9 | 15.8 |
| Free-throw attempts | 294 | 16.0 | **15.7** | 18.0 | 17.1 | 17.3 |
| Free throws made | 294 | 11.5 | **11.3** | 12.8 | 12.3 | 12.2 |

International entrants, 2025–26: CRPS of every forecast on every statistic (lower is better; the lowest in each row is bold). Per-40 rates and percentages as in Table 3 of the paper.

</div>

<div id="tab:testbasea">

| **Statistic** | **Players** | **Bidirectional** | **Forward-only** | **Ridge** | **Boosted trees** | **Gaussian process** |
|:---|---:|---:|---:|---:|---:|---:|
| Points per 40 | 1,071 | **2.24** | 2.25 | 2.31 | 2.28 | 2.27 |
| Rebounds per 40 | 1,071 | **0.92** | 0.93 | 1.00 | 0.93 | 0.95 |
| Assists per 40 | 1,071 | **0.62** | 0.63 | 0.66 | 0.63 | 0.63 |
| Steals + blocks per 40 | 1,071 | **0.44** | 0.45 | 0.48 | 0.45 | 0.46 |
| Turnovers per 40 | 1,071 | 0.45 | **0.45** | 0.49 | 0.48 | 0.48 |
| Field-goal attempts per 40 | 1,071 | **1.60** | 1.61 | 1.64 | 1.63 | 1.61 |
| Three-point attempts per 40 | 1,071 | 1.11 | **1.11** | 1.26 | 1.21 | 1.20 |
| Free-throw attempts per 40 | 1,071 | **0.92** | 0.92 | 0.95 | 0.92 | 0.93 |
| Share of attempts from three | 1,089 | 8.88 | **8.86** | 10.6 | 9.82 | 9.78 |
| Two-point % | 956 | **4.62** | 4.64 | 4.78 | 4.75 | 4.77 |
| Three-point % | 743 | 3.82 | 3.81 | 3.85 | 3.80 | **3.77** |
| Free-throw % | 773 | 5.86 | **5.85** | 6.05 | 5.90 | 5.89 |
| Games played | 1,748 | 6.16 | **6.11** | 6.79 | 6.54 | 6.67 |
| Minutes | 1,748 | 154.6 | **153.5** | 161.6 | 155.8 | 158.6 |
| Points | 1,748 | 59.7 | **59.4** | 61.9 | 60.3 | 61.2 |
| Rebounds | 1,748 | 24.6 | **24.4** | 25.6 | 24.8 | 25.1 |
| Assists | 1,748 | 11.9 | **11.9** | 12.6 | 12.0 | 12.3 |
| Steals + blocks | 1,748 | 8.20 | **8.14** | 8.54 | 8.24 | 8.36 |
| Turnovers | 1,748 | 9.17 | **9.04** | 9.56 | 9.29 | 9.42 |
| Three-point attempts | 1,748 | 19.7 | **19.7** | 20.7 | 20.1 | 20.3 |
| Three-pointers made | 1,748 | 6.92 | **6.91** | 7.20 | 7.00 | 7.05 |
| Two-point attempts | 1,748 | 28.8 | **28.7** | 30.2 | 29.5 | 29.6 |
| Two-pointers made | 1,748 | 15.1 | **15.1** | 15.8 | 15.5 | 15.6 |
| Free-throw attempts | 1,748 | 17.0 | **17.0** | 17.7 | 17.4 | 17.6 |
| Free throws made | 1,748 | 12.5 | **12.4** | 13.0 | 12.8 | 12.8 |

All first-year players, 2025–26: CRPS of every forecast on every statistic (lower is better; the lowest in each row is bold). Per-40 rates and percentages as in Table 3 of the paper.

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
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.91</td>
<td style="text-align: right;">0.98</td>
<td style="text-align: right;">0.211</td>
<td style="text-align: right;">0.94</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.98</td>
<td style="text-align: right;">0.191</td>
</tr>
<tr>
<td style="text-align: left;">Forward-only</td>
<td style="text-align: right;">0.95</td>
<td style="text-align: right;">0.90</td>
<td style="text-align: right;">0.99</td>
<td style="text-align: right;">0.204</td>
<td style="text-align: right;">0.95</td>
<td style="text-align: right;">0.93</td>
<td style="text-align: right;">0.98</td>
<td style="text-align: right;">0.189</td>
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
| With a club or youth record | 237 | \+$`0.65\ [`$+$`0.40,`$+$`0.89]`$ |
| National-team games only | 57 | \+$`0.14\ [`$-$`0.27,`$+$`0.54]`$ |
| Difference |  | \+$`0.51\ [`$+$`0.04,`$+$`0.98]`$ |

The later-career gain for international entrants by kind of pre-college record: nats per player, the bidirectional against the forward-only model, each the mixture of its five fits. A descriptive breakdown specified before it was computed.

</div>

</details>

<details>
<summary><b>How the Recruits Were Chosen</b></summary>

The two recruits in Section 5 of the paper were chosen from preseason records only, by a rule fixed before any of their forecasts was computed. Eligible players were the 2026–27 freshmen of our forecast cohort (282 players with a record the model can read) who had at least ten club or youth games released by the forecast date, 1 October 2026: 151 players, 132 of them with a senior league as their main competition and 18 with a youth competition. Headline production was raw points per 40 minutes in those games. Among eligible players in the middle half by that rate (13.7 to 18.2), the pair is the one senior-league player and one youth-competition player with the smallest difference (16.21 and 16.22). What the figure shows was also fixed in advance: each recruit at his own destination and at the same five destination profiles, with the forecasts of both versions of the model.

</details>

<details>
<summary><b>The Same Players in College and Abroad</b></summary>

<figure id="fig:app-paired" data-latex-placement="!htbp">
<img src="conference_paper/figures/fig_paired_careers.png" />
<figcaption>The same players, measured in college and then abroad. Each panel is one professional league: points, rebounds, and assists per 40 minutes in a former NCAA player’s first two seasons there, against his player efficiency rating in his last college season, with the least-squares line and the correlation (0.17 to 0.46). Built from the September 2026 data; no model is involved. The association shows that later records carry information about college performance; it does not show that the information helps forecast incoming players.</figcaption>
</figure>

</details>

<details>
<summary><b>The 2025–26 Test of an Earlier Configuration</b></summary>

Before the data rebuild and the final configuration, an earlier configuration was tested on 2025–26 under a protocol written before scoring. The test is kept here as recorded.

The 2025–26 season was the test season. Its protocol was written on 29 September 2026, after the season had been played and before any model was scored on it. It fixed the data, the two versions, the cohorts, the score, and a primary and a replication fit, and each fit was scored once. The primary cohort is the 307 first-year players with international, national-team, or showcase games; the 266 international entrants are a secondary cohort (Table 12). On the primary fit the gain is positive with an interval that includes zero. On the replication fit the interval lies above zero. We read the test as consistent with the validation results and less decisive than them.

<div id="tab:test">

| **Cohort** | **Players** | **Primary fit** | **Replication fit** | **Average of the two** |
|:---|---:|---:|---:|---:|
| Primary: international, national-team, or showcase history | 307 | $`+0.26\ [-0.12,+0.64]`$ | $`+0.52\ [+0.16,+0.88]`$ | $`+0.39\ [+0.10,+0.68]`$ |
| Secondary: international entrants | 266 | $`+0.27\ [-0.14,+0.68]`$ | $`+0.56\ [+0.17,+0.95]`$ | $`+0.42\ [+0.10,+0.73]`$ |

The 2025–26 test: later-career gain in nats per player. The test protocol, written before scoring, named the cohorts and the primary and replication fits; averaging the two fits was adopted after both had been scored.

</div>

Three things separate the test from the validation comparisons. It evaluates an earlier configuration (Table 2). Its forward-only model standardized its inputs with the same statistics as the bidirectional model, computed over a sample of game records of which about 15% were later non-NCAA records that the forward-only model excluded from its inputs; none came from the scored season or from the held-out entrants. And its population differs: the data build of the time lacked most entrants who went on to play no games, so 3 of its 266 entrants have zero-game seasons, against 30 of the 293 with linked outcomes in a later build; the other 27 are roster rows added to the data after the test was scored. The smaller gain coincides with a larger direct training sample and a different entrant population; these comparisons do not distinguish their contributions. The 2025–26 outcomes have since been used in later analyses, including the final model’s results in Section 4 of the paper.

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
