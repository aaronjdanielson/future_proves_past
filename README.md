<p align="center">
  <img src="assets/fig_case_distributions_dark.png" alt="What the models expected, and what happened: six international freshmen from 2025–26" width="880">
</p>

<h1 align="center">Future Proves Past</h1>
<p align="center"><b>Learn backward. Predict forward.</b><br>
Forecasting the first NCAA season of international recruits from their pre-college games,<br>
trained with the help of 10,000+ former NCAA players who later played abroad.</p>

<p align="center">
  <img src="https://img.shields.io/badge/tests-299%20passing-brightgreen" alt="299 tests">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/player--games-6.6M-8A2BE2" alt="6.6M player-games">
  <a href="#replicate-the-abstract"><img src="https://img.shields.io/badge/replication-data%20%2B%20models-0F8A6B" alt="replication: data + models"></a>
  <img src="https://img.shields.io/badge/2026--27%20forecasts-282%20freshmen-orange" alt="282 freshmen forecast">
</p>

<p align="center">
  <img src="assets/fig_scoreboard_dark.png" alt="How many times more probable the seasons that happened were with later-career training: 3.3× in 2021–22 (n 105, four fits), 2.6× in 2022–23 (n 124, four fits), 2.2× in 2023–24 (n 153, a season further ahead), and 1.5× on the registered one-shot test of 2025–26 (n 307, scored September 2026)." width="880">
</p>
<p align="center"><sub>Freshmen with tracked pre-college games. Each number compares the model trained with former players' later careers against the same model trained without them: the geometric mean, over players, of how many times more probable the season that happened was. Every season is out of sample; 2025–26 was registered before it was scored. <a href="#does-learning-backward-help">Details</a>.</sub></p>

<p align="center">
  <a href="#the-idea-in-thirty-seconds"><b>The idea</b></a> &nbsp;·&nbsp;
  <a href="#does-learning-backward-help"><b>The evidence</b></a> &nbsp;·&nbsp;
  <a href="#what-we-tried-next"><b>What we tried next</b></a> &nbsp;·&nbsp;
  <a href="#forecasts-for-202627"><b>2026–27 forecasts</b></a> &nbsp;·&nbsp;
  <a href="#replicate-the-abstract"><b>Replicate</b></a>
</p>

<p align="center">The data and saved models behind the SSAC27 abstract, with step-by-step replication instructions, are under <a href="#replicate-the-abstract">Replicate the abstract</a>.</p>

---

## The idea in thirty seconds

College programs commit roster spots and money to international prospects before those players have played a single NCAA game. The data that would tell you how a Serbian junior league or the U18 EuroBasket translates to the Big 12 is thin: a few hundred players a decade ago, 113 experienced entrants in 2025–26.

But the *reverse* transition is huge. More than ten thousand former NCAA players went on to play in international leagues and for national teams, and every one of them is measured on both sides of the same gap: we know their college seasons, and we know what they did abroad.

Our hypothesis is that competitions share a translation structure: each league is a different measurement of the same players, so a career observed in either direction can teach how production travels. So we train one network on two jobs. **Forward:** pre-college games → the coming NCAA season. **Backward:** post-college games → the college season we already know. The second job is only there to teach the first.

```mermaid
flowchart LR
  subgraph B["Learn backward (auxiliary task)"]
    direction LR
    L["Later international and<br/>national-team games"] --> N1[("Shared game tower")] --> K["Known NCAA seasons"]
  end
  subgraph F["Predict forward (the forecast)"]
    direction LR
    R["Recruit's earlier games"] --> N2[("Same parameters")] --> S["Freshman season<br/>distribution"]
  end
  N1 -. same weights .- N2
  classDef back fill:#A78BFA,stroke:#7C5CE0,color:#0F172A
  classDef fwd fill:#34D399,stroke:#0F8A6B,color:#0F172A
  classDef tower fill:#FBBF24,stroke:#D97706,color:#0F172A
  class L,K back
  class R,S fwd
  class N1,N2 tower
  style B fill:none,stroke:#A78BFA,stroke-width:2px
  style F fill:none,stroke:#34D399,stroke-width:2px
```

A worked example from the paper. A forward example takes a prospect's games at about age 19 and predicts the NCAA season that opens when he is 20: the history sits one year *before* the target. A reconstruction example takes a former player's games at about age 23 and reconstructs that same season at 20: the history sits three years *after* it. Age and signed time tell the network which job it is doing; the reconstruction example needs no pre-college history at all, which is why the large population of former players can teach it. The paper's three questions follow directly:

1. Does including post-NCAA international and national-team game histories improve forward freshman forecasts through shared parameters?
2. Which targets benefit: playing opportunity, production rates, or shooting efficiency?
3. Do any gains extend to freshmen with no recorded international or national-team experience?

The picture at the top shows what the answer to the first question buys. Red is a control model trained the ordinary way; purple is the same architecture trained with the former players' later careers; the gold line is what actually happened. Tomislav Buljan's season at New Mexico was twenty million times more probable under the purple model.

## What it predicts

Not a number. A **whole season as a probability distribution**: whether the player appears at all, games and starts, minutes, and thirteen box-score counts (field goals by zone, free throws, rebounds, assists, steals, blocks, turnovers, fouls), everything coupled through an explicit opportunity-before-production structure. From draws of that distribution we read off anything a scout asks for: P(400+ minutes), minutes per game *if he plays*, PER, usage, true shooting, per-40 rates.

Inputs are every tracked game before the season's cutoff (1 October): 6.6 million player-games in the current tables, from 152 international club competitions, 78 national-team competitions, the main US showcases and the NCAA itself, each game encoded with its box score, opponent strength, competition, age group, the player's age that day and a handful of clocks; plus static context (bio, recruiting rank, prior league, and the destination team with its returning players and style of play).

## How it works

<p align="center">
  <img src="assets/game_tower_reference.png" alt="Game history to season forecast: the reference game tower" width="820">
</p>

The reference tower does three things. It **encodes each game** into a vector with one small shared network. It **summarizes the history** with fixed weights, an exposure-weighted long-run mean and a recency-weighted recent mean, plus the contrasts between them, so established performance and recent form are both visible, and attaches evidence about how much history there is. It **combines** that summary with the destination context, the player's age and the signed time to the target, and maps the result to the parameters of the season distribution. International games and any prior NCAA games get separate summaries. There is no learned attention, the tower has 60,683 parameters, and a game that happened after the target is simply never shown to a forward example.

The backward task updates exactly the parts a forward forecast uses: the game encoder, the fusion networks, the translator and the outcome heads. That shared path is what the experiments measure. Dates do the rest. A forward example sees only games dated before the season and released by its cutoff; a reconstruction example sees only games dated after that season ended. Nothing fitted, not even the feature standardization, may use a record released after the training cutoff.

## Does learning backward help?

Every comparison is paired on the same players, scored by the log probability the model assigns to the season that happened, with a **strict control** that never sees a game dated after a player's first college season. Rolling folds, dated cutoffs, one registered one-shot test.

> [!NOTE]
> Every season shown is out of sample. Each row's models were trained only on seasons before the one scored, every input game was released before the forecast cutoff, and the 2025–26 comparison was registered before that season was scored. It was registered after the season had been played (a locked retrospective holdout), and the registration names one fit as primary and one as replication; both are in the table below.

<p align="center">
  <img src="assets/fig_evidence_dark.png" alt="Later-career training, season by season: probability ratios with 95% intervals for freshmen with tracked pre-college games. 2021–22, four fits: 3.3× [2.1, 5.2]. 2022–23, four fits: 2.6× [1.6, 4.2]; a season further ahead: 2.4× [1.5, 4.0]. 2023–24, a season further ahead: 2.2× [1.5, 3.3]. 2025–26, registered one-shot test, scored September 2026: 1.5× [1.1, 2.0]." width="860">
</p>

| Freshmen with international, national-team or showcase games | Fits | Gain, nats per player [95% CI] | Probability ratio | Share improved |
|---|---|---|---|---|
| 2021–22, held out (n 105) | four | **+1.18** [+0.73, +1.64] | 3.3× | 73% |
| 2022–23, held out (n 124) | four | **+0.97** [+0.50, +1.44] | 2.6× | 65% |
| 2022–23, a season further ahead (n 124) | two, mixed | **+0.88** [+0.39, +1.38] | 2.4× | |
| 2023–24, a season further ahead (n 153) | two, mixed | **+0.80** [+0.40, +1.20] | 2.2× | |
| 2025–26, registered test (n 307): average of its two fits | two | **+0.39** [+0.10, +0.68] | 1.5× | 50% |
| — registered primary fit | one | +0.26 [−0.12, +0.64] | 1.3× | |
| — registered replication fit | one | **+0.52** [+0.16, +0.88] | 1.7× | |

The probability ratio is e^gain: the seasons that actually happened were that many times more probable, as a geometric mean over players, under the model that learned backward. Bold marks a 95% interval above zero. Single fits: 2021–22 +1.08, +1.24, +1.63 and +0.79, every interval above zero; 2022–23 +0.53, +2.10, +0.54 and +0.72, all positive with two intervals above zero; the test +0.26 [−0.12, +0.64] for the registered primary fit and +0.52 [+0.16, +0.88] for the replication fit. "A season further ahead" is the deployment horizon: the model is trained through season *v*−2, stopped on *v*−1 and scored on *v*+1, reading season *v* only as history, and its two fits are mixed as the published forecasts are. The held-out cohorts are players with international or national-team games; the test cohort also counts the 23 freshmen whose only tracked games are US showcases. On the test, the continuous ranked probability score (CRPS) improves by 6–8% for season minutes, points, rebounds and assists.

For international entrants alone (n 94 and 105) the four-fit gains are +1.17 [+0.68, +1.67] and +0.92 [+0.46, +1.39], positive in all eight fits. The benefit is selective: freshmen without tracked games lose a little when the careers are added (−0.06 [−0.09, −0.02] and −0.03 [−0.07, +0.02] nats), and all freshmen together gain +0.05 and +0.06, with intervals touching zero.

**Why is the gain smaller in 2025–26?** We have more forward examples. The backward task matters most when direct examples of the international-to-NCAA move are scarce, and they are becoming less scarce: the fits scored on 2021–22 had seen about 1,600 international entrants' first seasons, the fits scored on 2025–26 about 2,100, and the 2025–26 entering class is far larger than any before it (313 entrants, against at most 181). As the direct evidence grows, the control already knows more of what the later careers teach. The test cohort is also broader and more than twice as large as the held-out ones, and no experiment here separates these effects.

> [!IMPORTANT]
> The first four rows are development evidence. They are out of sample, but they had been inspected, and they were scored in November 2026 after three blocks of input were added to the model (see [What we tried next](#what-we-tried-next)); those inputs were chosen on 2021–22 and 2022–23, on overall accuracy rather than on this comparison. The registered test was scored once, in September 2026, with the inputs the model had then. Its registration (29 September 2026) named the cohort of 307 and designated one fit as primary and the other as replication. The primary fit's gain has an interval that includes zero and the replication fit's does not; the two-fit average shown in the table and the figures was adopted after both had been scored. A one-shot test is not rescored, so the next test is the 2026–27 season now being played.

> **Known issue, 16 November 2026.** One input, the data provider's eligibility class, marks redshirt seasons after the fact in the seasons through 2024–25. The full model and the control both read it. The gain above persists among international entrants without the label (+1.02 across the two paired seasons, against +0.95 with them), and the registered test has one labelled player; but both models were trained with the label, so the refit is the real test. It does flatter both models' absolute accuracy in the development seasons, and the published 2026–27 forecasts, where no player carries the label yet, are probably too confident that a first-year player will appear. A refit that does not read the field is running; these numbers, the figures and the forecasts will be updated when it is done.

<details>
<summary><b>Terms used on this page</b></summary>

- **Log score, in nats.** The log of the probability a model gave to the season that actually happened. A gain of +1 nat per player means the actual seasons were e ≈ 2.7 times more probable, on average.
- **Probability ratio.** e^gain: the geometric mean, over players, of how many times more probable the actual season was under the full model than under the control.
- **CRPS.** The continuous ranked probability score: the expected distance between a forecast distribution and the value that happened, in the statistic's own units; lower is better. Skill is the share of the control's CRPS that the full model removes.
- **Strict control.** The same model trained without any game dated after a player's first college season, so it never learns from later careers.
- **Held-out season.** A season scored by fits trained only on earlier seasons. The **registered test**, 2025–26, had its comparison and metrics written down before it was scored, and was scored once.
- **Fit.** One training run with one random seed. 2021–22 and 2022–23 were each fitted four times and the registered test twice; a row averages its fits' gains player by player before the interval is taken (for the registered test that average was adopted after both fits were scored; the registration reports them separately). "Mixed" means the fits' forecast distributions are averaged first, as in the published forecasts.

</details>

### Things the abstract had no room for

These analyses were run on the fits of September 2026, before the model's inputs were extended; where they quote gains for 2021–22 and 2022–23, they are those fits' gains (+1.75, and +0.84 and +0.86). The points on the loss weight, first-season labels, re-weighting and the 793-player holdout come from robustness runs that are not part of the release; the rest can be checked against it.

- **The gain is a breakout detector.** Per-player gains are heavy-tailed: in 2022–23 the ten largest cases carry 89% and 77% of the summed gain in the two fits (mean +0.84 → +0.10 and +0.86 → +0.22 without them), and 69% in 2021–22. The median player gains a modest 1.2–1.7× in probability. What the auxiliary data buys is the ability to take seriously the international freshman who becomes a real contributor, which the control treats as near-impossible.
- **Where the gain lives.** On the held-out seasons most of it is *production given playing time* (+1.26, +0.63 and +0.76 nats, every interval above zero); playing time adds less (+0.49 in 2021–22; +0.22 and +0.10 in 2022–23, intervals crossing zero), and shooting percentages almost nothing. On the registered test the balance shifted toward playing time (replication fit: +0.33 against +0.19 for production). Freshmen without any international or national-team history do not benefit: a small loss on the held-out seasons (−0.08 to −0.10 nats, intervals below zero) and no difference on the test (−0.04 and −0.01).
- **Against the recruiting industry.** On the registered 2025–26 test the full model's rank correlation with realized minutes was 0.40–0.43 against 0.23 for the 247Sports composite, with points 0.43–0.46 against 0.28, and its AUC for identifying 400-minute contributors 0.69–0.72 against 0.61 (all 307 players; recruits without a composite rank are placed last, ties broken by height).
- **How much more auxiliary signal is there?** Tripling the weight of the backward task changed nothing (−0.03 [−0.32, +0.26]). Re-weighting training toward first seasons helps the big no-history cohort (+0.05 to +0.23 nats) and is neutral for the history cohorts. We expected the next gains to come from architecture and data coverage rather than the loss; [What we tried next](#what-we-tried-next) reports how that went.
- **The ranking power is the system's; the paired gain is the data's.** The strict control also beats the 247Sports composite at ranking (rank correlation with minutes 0.37, with points 0.41–0.42, AUC 0.68–0.69). What the former players' careers add shows up in the probability assigned to whole seasons, not in a reshuffled ranking.
- **Every college season is a teacher.** Restricting every training label, forward and backward, to first seasons (in both arms) shrinks the paired gains to +0.21, +0.12 and −0.09 nats. Later college seasons supply three times as many reconstruction labels (26,029 against 7,849 on one fold) and sit closer in time to the professional careers.
- **Careers are long.** The median post-college game lies 7.6 years after the player's first NCAA season; a four-year window after college would discard 89% of them. The model uses every later season available at the training cutoff.
- **The backward task works on unseen players.** On 793 former players held out entirely, predicting their known college seasons from their later careers alone beats an intercept-only model by 7.4 nats per season, 4.5 on freshman seasons.

<p align="center">
  <img src="assets/fig_breakout_ladder_dark.png" alt="Every international entrant of the 2025–26 test season, sorted by probability ratio" width="820">
</p>

**Hall of breakouts, 2025–26** (how many times more probable the full model found the actual season): Tomislav Buljan, New Mexico, ×20 million · Ilias Kamardine, Ole Miss, ×158,000 · Tim Rudovskii, Bryant, ×21,000 · Dylan Ducommun, Northern Illinois, ×8,200 · Thijs De Ridder, Virginia, ×5,200 · Filip Brankovic, Texas-RGV, ×3,500. The ladder above is every international entrant of that season, not just the winners: 47% improved, median ×0.94.

## What we tried next

Each candidate below was compared with the model it would replace, paired on the same players. For the last two the adoption rule was fixed before any score existed: a gain for international entrants on both evaluation seasons, with a 95% interval above zero, and no harm to other freshmen.

| Candidate | What changed | What happened | Verdict |
|---|---|---|---|
| **More inputs** | Each player's prior league, the destination team's returning players and style of play, a fill for missing recruiting ranks | All freshmen +0.19 to +0.30 nats in four of four paired fits; all player-seasons +0.09 to +0.23 | **Adopted**, November 2026: part of the model on this page |
| Still more inputs | International plus-minus anchors and usage shares; per-game league strength; lower-division box scores | The first hurt every cohort; the others did not hold up for international entrants | Not adopted |
| A nearer backward reader | Which of a former player's later games the backward task reads | No detectable change for entrants; −0.09 nats over all player-seasons in one of two fits | Not adopted |
| Distillation from a future-informed teacher | A teacher that sees later careers supplies shooting targets to the forecaster | All freshmen −0.01 [−0.02, +0.00]; entrants +0.03 [−0.06, +0.11] (one fit) | Not adopted |
| Post-fit head adaptation | The output heads are re-fitted on the latest season's freshmen | All freshmen +0.17 [+0.15, +0.20] over two seasons; entrants +0.05 [−0.04, +0.13] | Not adopted for entrants |
| A latent-career model | A different architecture: one evolving state per player and season, read by every league | All freshmen +0.71 [+0.65, +0.77]; entrants +0.15 [−0.15, +0.44]; returning players −0.67 [−0.72, −0.62] | Not adopted for entrants |

Two of the rejected candidates are results in their own right. Head adaptation and the latent-career model both improve forecasts for freshmen at large, the group the careers do not help. Neither showed a clear gain for international entrants, who are the subject here, so the model stayed as it is.

The latent-career model also sharpens the main finding. On the same two seasons, later-career training improved entrant forecasts by +0.95 [+0.60, +1.30] nats in this model and by a smaller +0.14 [+0.02, +0.27] in the latent model (the second interval includes zero when the two fits' scores are averaged instead of mixed). Later-career supervision helped in both; how much it helps depends on the modelling recipe. All of this is development evidence on seasons already inspected, from one tested recipe per candidate.

## Where freshmen come from, and how production travels

<p align="center">
  <img src="assets/fig_league_translation_dark.png" alt="League translation: forecast first-season PER by league of origin" width="820">
</p>

The model's ranking of leagues by forecast first-season PER tracks an independent measure of league strength, the cross-league RAPM calibration (rank correlation 0.55). Realized PER by league, at about ten players a league, is too noisy to confirm or refute it (rank correlation −0.09). A second check uses the former players directly: the production ratio each league implies from the players who *left* college for it, against the ratio the model *applies* to players arriving from it, agree with rank correlation 0.79 across the seven best-covered leagues.

There is a formal version of this. Projecting the fitted model onto standardized player profiles over a declared reference population yields an NCAA-equivalent translation rule for each statistic: an exchange rate from production in a league to implied NCAA production. Under a multiplicative form those rates act as league difficulties, so a composite such as PER would order the leagues on one NCAA scale. Any such ordering is model-implied and specific to a target, a population and a horizon, not a causal league effect; the figure above is a first empirical look, not the finished analysis.

## What it does not claim

**Reverse history is not a new idea; the controlled test is the contribution.**

| | Prior work | This project |
|---|---|---|
| **Translating across leagues** | Glazer's G League-to-NBA translation factors (matching and difference-in-differences); Penner's 22,500 players across 110 leagues | Translation learned inside one network, from former players measured on both sides of the gap |
| **Recruiting international players** | Practitioner models: Kalinowski's Recruit Points, The Resource Nexus, QuantCat (a prospect compared with former NCAA players of similar overseas dominance); Held's freshman-impact poster | A forecast of the whole first season as a probability distribution |
| **Validation** | The practitioner models are published as method descriptions, not validated benchmarks | A strict control, dated cutoffs and a registered one-shot test season, with the gain decomposed by target and cohort |

- **Later careers alone cannot identify the forward mapping.** Professionals and incoming recruits differ in age, selection, role and competition. Signed time and age let the model represent those differences; they do not erase them, which is why forward labels and forward validation stay essential and why a zero-weight comparator is always run.
- **Opportunity is the hard part.** A freshman's minutes depend on a roster that is only partly known before arrival. Prior team ratings and returning-production shares describe the destination; they do not allocate its minutes. That is why the exhibits show efficiencies, and why minutes forecasts carry wide intervals.
- **Later careers are not shown to be necessary.** The gain is established in this architecture. In one two-season study a differently built model, trained without later international careers, had a nearly identical entrant score to this model trained with them (difference +0.005 [−0.295, +0.305] nats, an interval too wide to call them equal). The claim is that later careers help here, and that a shared translation between leagues is the hypothesis that motivated trying; the forecasting gains support that transfer without establishing its mechanism.
- **A probabilistic output is not automatically calibrated.** On two development seasons the model's 90% intervals for season minutes, points, rebounds and assists covered 85–90% of international entrants' outcomes and 78–83% of all freshmen's, so its intervals are somewhat too narrow for freshmen at large. A post-fit correction narrows that gap (see [What we tried next](#what-we-tried-next)) and was not adopted, because it showed no clear gain for entrants.
- **Coverage drifts.** Date of birth is missing for 27% of eligible player-seasons in 2017–18 and 72% in 2025–26 (international entrants: at most 3% in any season); starter flags on international games went from 56% to 100% coverage in the current data build. Masks and evidence features carry the known share, but a mask does not remove the shift.

## Forecasts for 2026–27

The prospective cohort is every 2026–27 freshman in his first NCAA roster season for whom the model has at least one tracked pre-college game: **282 players**, 220 of them international. By history: 141 club and national team, 47 club only, 69 national team only, 25 US showcase only. Median history: 28 tracked games; a quarter have 74 or more.

> [!IMPORTANT]
> The inputs were frozen on 1 October 2026, before the season; no 2026–27 game enters them (the latest NCAA game in the tables is from 6 April 2026). The forecasts were reissued on 10 November 2026, a week into the season, after the model's inputs were extended, and will be scored when the season ends in March 2027. They are a commitment, not a validation. The 1 October issue remains in the `ssac27-abstract` release.

All 282 were forecast by the deployment fits: trained through 2024–25 plus half of the 2025–26 players and stopped on the other half, twenty epochs each, the two halves pooled; 2,000 simulated seasons per player, once with and once without the former players' careers in training. Minutes per game are conditional on appearing. The frozen files carry the run names and data digests.

<p align="center">
  <img src="assets/fig_forecast_2027_dark.png" alt="2026–27 forecasts for fourteen high-profile international freshmen: chance of a 400-minute season, season minutes and PER, with and without the post-NCAA data" width="860">
</p>

**High-profile international freshmen.** For the best-known arrivals the two models nearly agree (Boumtje-Boumtje at Duke 0.89 with the careers against 0.91 without, Kusturica at UCLA 0.85 against 0.88). The careers raise Muurinen at Arkansas (0.54 → 0.63) and Stojkovic at St. John's (0.04 → 0.17) and lower Suigo at Villanova (0.74 → 0.55) and Sojic at TCU (0.34 → 0.05).

<details>
<summary><b>The numbers behind the figure</b></summary>

| Player | Team | Nationality | Tracked games | P(400+ min) with / without | Min/game if plays | PER with / without |
|---|---|---|---|---|---|---|
| Joaquim Boumtje-Boumtje | Duke | Spain / United States | 43 | 0.89 / 0.91 | 19.7 | 20.7 / 22.5 |
| Nikola Kusturica | UCLA | Serbia | 48 | 0.85 / 0.88 | 19.2 | 15.9 / 17.6 |
| Miikka Muurinen | Arkansas | Finland | 41 | 0.63 / 0.54 | 16.4 | 15.3 / 14.8 |
| Kaan Onat | Tennessee-Martin | Turkiye | 59 | 0.63 / 0.57 | 20.4 | 13.2 / 11.9 |
| Luigi Suigo | Villanova | Italy | 74 | 0.55 / 0.74 | 15.8 | 17.0 / 17.9 |
| Vuk Lazarevic | Ohio State | Serbia | 2 | 0.30 / 0.23 | 12.9 | 15.4 / 15.3 |
| Marcus Moller | Michigan | Denmark | 35 | 0.20 / 0.14 | 10.1 | 13.0 / 13.3 |
| Lazar Stojkovic | St. John's | Serbia | 36 | 0.17 / 0.04 | 9.6 | 11.6 / 10.2 |
| Mark Morano Mahmutovic | Syracuse | Slovenia | 68 | 0.15 / 0.18 | 11.2 | 9.3 / 8.3 |
| Gunars Grinvalds | UCLA | Latvia | 47 | 0.09 / 0.03 | 8.7 | 9.5 / 7.1 |
| Milos Sojic | TCU | Serbia | 37 | 0.05 / 0.34 | 9.2 | 11.9 / 15.1 |
| Stefan Plisnic | VCU | Serbia | 49 | 0.04 / 0.07 | 8.1 | 11.7 / 9.0 |
| Martin Tonejc | Rutgers | Slovenia | 23 | 0.03 / 0.05 | 8.2 | 8.0 / 9.4 |
| Arturas Butajevas | Florida | Lithuania | 50 | 0.02 / 0.07 | 6.9 | 13.3 / 12.5 |

</details>

**Where the former players' careers change the forecast most.** Across the cohort the model trained with the careers is the more cautious (mean P(400+ min) 0.30 against 0.34 without them; international group mean PER 10.9 against 11.2). The two disagree sharply about individuals: 31 players are lowered by more than 0.30 in P(400+ min) and 13 raised. The disagreements cluster where the backward task has the most to say, players with long club histories heading to mid-majors, and most of those are lowered.

*Raised most by the careers:*

| Player | Team | History | Tracked games | P(400+ min) with / without | PER with / without |
|---|---|---|---|---|---|
| Kobe McDowell-White | Chattanooga | club only | 15 | 0.45 / 0.03 | 9.5 / 7.1 |
| Saliou Niang | LSU | club + national | 163 | 0.67 / 0.26 | 12.2 / 10.8 |
| Elisee Assui | Florida State | club + national | 88 | 0.45 / 0.03 | 10.7 / 10.0 |
| Jayden Hodge | Northwestern | national only | 27 | 0.75 / 0.36 | 12.9 / 13.6 |
| Narcisse N'Goy | Auburn | club + national | 146 | 0.69 / 0.33 | 20.3 / 15.9 |
| Cameron Williams | Duke | showcase only | 3 | 0.44 / 0.09 | 18.5 / 14.4 |
| Deron Rippey Jr. | Duke | showcase only | 2 | 0.58 / 0.23 | 13.2 / 10.5 |

*Lowered most by the careers:*

| Player | Team | History | Tracked games | P(400+ min) with / without | PER with / without |
|---|---|---|---|---|---|
| Kajus Mikalauskas | Texas-Arlington | club + national | 120 | 0.06 / 0.89 | 6.5 / 10.5 |
| Armandas Bancevicius | Tennessee-Martin | club + national | 126 | 0.13 / 0.89 | 10.4 / 15.0 |
| Gabrielius Jokubauskas | Northern Kentucky | club + national | 100 | 0.11 / 0.86 | 9.3 / 14.0 |
| Dominykas Daubaris | California | club + national | 72 | 0.13 / 0.81 | 9.4 / 12.6 |
| Jonas Zilinskas | California Baptist | club + national | 96 | 0.25 / 0.91 | 12.7 / 16.3 |

All 282 freshmen, with and without the careers side by side, are in `FORECASTS_2026_27_deploy_v19_pooled_WITH_WITHOUT.md` in the release (see [Replicate the abstract](#replicate-the-abstract)); the per-model files with intervals are `FORECASTS_2026_27_deploy_v19_pooled.md` and `FORECASTS_2026_27_deploy_control_v19_pooled.md`. The PER shown here is the rate forecast from `FORECAST_RATES_2026_27_deploy_v19_pooled.md`. The cohort list is [`data/forecast_2027_cohort.csv`](data/forecast_2027_cohort.csv).

## How the experiment is run

- **Prediction unit.** A player's season with one team. Target: the season as drawn above; the schedule length is a labeled condition, never an input.
- **Rolling folds.** Fold *v* trains on seasons through *v*−2, chooses its stopping epoch on *v*−1, and scores *v* once. Development 2019–20 to 2022–23; selection 2023–24 and 2024–25; **registered one-shot test 2025–26**; deployment 2026–27. The paired comparisons with the strict control were run on the two most recent development folds, 2021–22 and 2022–23.
- **Cross-stopping for deployment.** The last labeled season is split into two fixed halves; one model trains on everything plus half 1 and stops on half 0, the second the reverse; the forecast is their mixture. The registered test used no cross-stopping: its models trained through 2023–24 and stopped on 2024–25, and 2025–26 entered nothing until it was scored. Only then did it become the last labeled season for deployment.
- **Arms.** `A` forward only; `AR` forward plus the backward task on the former players' careers; the strict control `A⁻` additionally never sees a game dated after a player's first college season, in any input, pool or window. Against the ordinary arm `A`, which keeps those later games as inputs but has no backward task, the full model gains +1.60 [+0.70, +2.50] in 2021–22 and +0.01 [−0.47, +0.50] and +0.73 [+0.19, +1.27] in the two 2022–23 fits.
- **Evaluations since the test.** After its inputs were extended in November 2026 the model was paired with its strict control on folds 2021–22 and 2022–23, four fits each (eight pairs), and on two chronological evaluations a season further ahead (2022–23 and 2023–24, two fits mixed). Candidates for replacing it were scored on those two chronological evaluations. None of this touched 2025–26.
- **Scoring.** Marginal log probability of the observed season, overtime summed out, verified against a quadrature with twice the nodes; paired differences with player-level standard errors; every comparison on identical units.
- **Reproducibility.** Write-once run manifests with the training curve, SHA-256 of the tables and the test registration; the one-shot test was registered before it was scored.

The reference tower has 60,683 parameters and trains in about fifteen minutes an epoch on a laptop CPU; a fit runs twenty epochs.

## What is in this repository

| Path | What |
|---|---|
| `fpp/data` | Dated data contracts: calendars and cutoffs, immutable game records, nested reconstruction windows, routing of games and summaries, rolling folds, the table assembler over the upstream stores; [`DATA_SOURCES.md`](fpp/data/DATA_SOURCES.md) describes the move to portal_pivot_db as the single source |
| `fpp/model` | The season distribution and its observed-data likelihood (NumPy/SciPy reference and a differentiable PyTorch twin), feature construction, the game tower, pooling, heads; the evaluated extensions (teacher, latent-career model), off by default; [`GAME_TOWER_INPUTS.md`](fpp/model/GAME_TOWER_INPUTS.md) lists what the tower reads per game and the inputs for players it cannot see |
| `fpp/experiments` | Training and scoring of one arm on one fold, fold reports, intercept-only recovery; the distillation and latent-career experiments |
| `fpp/calibration.py` | Post-fit calibration and head adaptation, evaluated and not part of the forecasts |
| `tests/` | 302 tests: likelihood identities, cutoff and leakage guards, strict-control masks, weighting, cross-stopping, every architecture option reproducing the registered model by default |
| `config/protocol.json` | The calendar, cutoffs, fold layout and numerical tolerances the code enforces. Its arm letters and four-year reconstruction horizon are the original design; the recipe actually compared (the full model against the strict control, every later season, two fits) is fixed in `TEST_REGISTRATION_2026.md` in the release |
| `replication/` | Frozen scoring scripts, the NCAA team totals and PER constants they read, the abstract source and its figure scripts, the scripts and data file behind this page's scoreboard, evidence and 2026–27 figures, and the archive checksums |
| `data/` | The 2026–27 forecast cohort |
| `assets/` | The figures shown here |

Not in the repository: the upstream game databases (built from public box scores), the paper source, and the local run scripts. The assembled tables those databases produce, and the saved models, are attached to a release (see [Replicate the abstract](#replicate-the-abstract)).

## Run it

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install -e ".[model,data,dev]"
python -m pytest tests -q                      # 299 tests, about three minutes
fpp smoke --out artifacts/smoke.json --draws 200 --score-first 3     # synthetic seasons, no data needed
fpp gradcheck --out artifacts/gradcheck.json                          # differentiable likelihood vs the reference
```

With the upstream stores available (read-only; the assembler never writes to them):

```sh
fpp build-tables --stores stores.json --out cache/tables_v19
fpp train --tables cache/tables_v19 --fold 2023 --arm AR --lambda-plus 1 --seed 20260901 \
          --out cache/runs/ARfull_2023 --recon-horizon-years none --recon-k 1,2,3,all
fpp train --tables cache/tables_v19 --fold 2023 --arm A --exclude-post-first-season-logs \
          --seed 20260901 --out cache/runs/control_2023
fpp report-run --run cache/runs/ARfull_2023 --compare cache/runs/control_2023 --tables cache/tables_v19
```

On tables v11 and later, `fpp train` uses the full input set by default: the base inputs plus each player's prior league, the destination team's returning players and playing style, and the On3 recruiting-rank fill. Saved runs record the feature set they were trained with and are always read with it.

Useful flags: `--cross-stop 0|1` and `--weighting season_balanced --first-year-share 0.5`; `fpp train --help` lists the rest. The architecture defaults reproduce the registered tower; the full model also takes `--recon-horizon-years none --recon-k 1,2,3,all`, as above.

## Replicate the abstract

Everything behind the SSAC27 abstract runs from flat files; no database is needed. The data and the saved models are attached to two GitHub releases, with SHA-256 sums in [`replication/SHA256SUMS`](replication/SHA256SUMS): `ssac27-abstract` holds the abstract's archives and the 1 October 2026 forecasts (about 475 MB in all); `production-2026-11` holds the deployment fits behind the 2026–27 forecasts above.

| Archive | Contents |
|---|---|
| `tables_v7.zip` | The assembled tables behind every number in the abstract: `games.parquet` (6,317,405 player-game lines, 73 columns), `units.parquet` (124,618 player-seasons, 82 columns), competition periods and the manifest whose hashes the code verifies. |
| `tables_v11.zip` | The tables behind the 1 October 2026 forecasts (6,561,231 lines, 97 columns), with the player, prior-league, destination-context, recruiting-rank and international-RAPM tables those forecasts read. |
| `runs_registered.zip` | The ten registered run directories, named `bc_ARfull_l1_<fold>_<seed>` (full model) and `bc_Aexcl_l0_<fold>_<seed>` (strict control) for folds 2022, 2023 and 2026 and seeds 20260901 and 20260902 (2022: the first seed only), with checkpoints, per-unit scores and per-player prediction tables; and the four deployment runs behind the 1 October forecasts, `bc_deployARfull_v11_l1_2027_<seed>` and `bc_deployAexcl_v11_l0_2027_<seed>`. |
| `results_docs.zip` | The result files behind the abstract, with their per-unit CSVs: `FIRST_RESULT_*`, `TEST_RESULTS_2026`, `TEST_IDENTIFICATION_2026_*`, `TEST_REGISTRATION_2026`, `CRPS_*`, and the 1 October `FORECASTS_2026_27_*` and `FORECAST_RATES_2026_27_*`. |
| `tables_v19.zip` | The deployment tables behind the 2026–27 forecasts above (6,561,231 lines, 98 columns; 125,063 player-seasons), built on 9 November 2026 from frozen snapshots of all eight upstream stores, with the player, prior-league, destination-context, recruiting-rank, international-RAPM and lower-division tables the deployment reads. |
| `runs_deploy_v19.zip` | The four deployment runs behind the forecasts above, `bc_deployARfull_v19_l1_2027_<seed>` and `bc_deployAexcl_v19_l0_2027_<seed>`, with checkpoints and manifests. |
| `forecasts_2026_27_v19.zip` | The frozen forecast files behind this page: `FORECASTS_2026_27_deploy_v19_*`, `FORECASTS_2026_27_deploy_control_v19_*` and `FORECAST_RATES_2026_27_deploy_v19_*`, with provenance and per-player head parameters. |

The tables hold per-game box-score lines and the player fields as they appear on public roster and federation sites (name, date of birth, nationality, height, weight, position); no contact, financial or medical fields. `replication/scripts/` holds the scoring scripts frozen as of the abstract; `replication/data/` holds the NCAA team totals and PER constants those scripts previously read from a database; `replication/abstract/` holds the abstract source and its figure scripts. Tested with Python 3.14.6, torch 2.11.0, pandas 3.0.2, NumPy 2.4.4, SciPy 1.17.1, pyarrow 23.0.1 and matplotlib 3.10.8, on CPU.

```sh
# 0. Install (see Run it), then fetch, verify and unpack the archives
mkdir -p cache out
for f in tables_v7 tables_v11 runs_registered results_docs; do
  curl -fL -o cache/$f.zip https://github.com/aaronjdanielson/future_proves_past/releases/download/ssac27-abstract/$f.zip
done
for f in tables_v19 runs_deploy_v19 forecasts_2026_27_v19; do
  curl -fL -o cache/$f.zip https://github.com/aaronjdanielson/future_proves_past/releases/download/production-2026-11/$f.zip
done
(cd cache && shasum -a 256 -c ../replication/SHA256SUMS && unzip -q -o tables_v7.zip && unzip -q -o tables_v11.zip \
   && unzip -q -o runs_registered.zip && unzip -q -o results_docs.zip -d ../docs \
   && unzip -q -o tables_v19.zip && unzip -q -o runs_deploy_v19.zip && unzip -q -o forecasts_2026_27_v19.zip -d ../docs)

# 1. Paired log scores from the saved checkpoints: exact, a few minutes per pair, no training
python3 replication/scripts/first_result.py --tables cache/tables_v7 \
    --with cache/runs/bc_ARfull_l1_2023_20260901 --without cache/runs/bc_Aexcl_l0_2023_20260901 \
    --label "full model vs strict control, 2022-23, fit 1" --out out/FIRST_RESULT_2023_s1.md

# 2. CRPS by statistic and the test season's log score (300 season draws per run and player; about five minutes)
python3 replication/scripts/crps_forecasts.py --tables cache/tables_v7 \
    --with cache/runs/bc_ARfull_l1_2026_20260902 --without cache/runs/bc_Aexcl_l0_2026_20260902 \
    --cohort primary --n-draws 300 --label "2025-26 test, fit 2" --out out/CRPS_2026_s2.md

# 3. Ranking the test freshmen against the 247Sports composite
python3 replication/scripts/identification.py --tables cache/tables_v7 \
    --predictions cache/runs/bc_ARfull_l1_2026_20260901/per_player_predictions_vs_Aexcl.csv \
    --label "fit 1" --out out/TEST_IDENTIFICATION_s1.md

# 4. Retrain a pair from scratch with the registered recipe (CPU, hours per run); fold 2026 adds
#    --test-registration docs/TEST_REGISTRATION_2026.md
fpp train --tables cache/tables_v7 --fold 2023 --arm AR --lambda-plus 1 --seed 20260901 \
          --recon-horizon-years none --recon-k 1,2,3,all --out cache/runs/my_ARfull_2023
fpp train --tables cache/tables_v7 --fold 2023 --arm A --exclude-post-first-season-logs \
          --seed 20260901 --out cache/runs/my_control_2023

# 5. The abstract's evidence figure, from the per-unit CRPS files in docs/ (needs matplotlib)
python -m pip install matplotlib
(cd replication/abstract && python3 make_evidence_crps_figure.py --docs ../../docs --show-training)

# 6. The 2026–27 figure on this page, from the frozen forecast files
python3 replication/readme/make_forecast_figure.py --docs docs --out out
```

What to expect (the registered values; Monte Carlo steps reproduce to the precision of their draws):

| Quantity | Value | File in `results_docs.zip` |
|---|---|---|
| 2021–22, joint log-score gain, freshmen with history (n 105) | +1.747 [+0.849, +2.644] nats, 5.74× | `FIRST_RESULT_ARfull_vs_Aexcl_2022.md` (gain), `CRPS_2022_s1_history.md` (ratio) |
| 2022–23, fit 1 (n 124) | +0.842 [+0.182, +1.502], 2.32× | `FIRST_RESULT_ARfull_vs_Aexcl_2023.md`, `CRPS_2023_s1_history.md` |
| 2022–23, fit 2 | +0.862 [+0.310, +1.415], 2.37× | `FIRST_RESULT_ARfull_vs_Aexcl_2023_s2.md`, `CRPS_2023_s2_history.md` |
| 2025–26 test, primary and replication fits (n 307) | +0.26 [−0.12, +0.64] and +0.52 [+0.16, +0.88]; averaged +0.39 [+0.10, +0.68], 1.5× | `TEST_RESULTS_2026.md`, `CRPS_TEST_2026_s*_primary.md` |
| 2025–26 test, CRPS skill for season minutes, points, rebounds, assists | fit 1: +7.5%, +4.9%, +4.2%, +5.2% (intervals include zero); fit 2: +9.4%, +7.0%, +8.5%, +9.3% (all above zero); averaged: +8.4%, +5.9%, +6.4%, +7.3% | `CRPS_TEST_2026_s*_primary.md` |
| 2025–26 test, Spearman with season minutes / AUC for 400 minutes | 0.40–0.43 / 0.69–0.72 (composite 0.23 / 0.61) | `TEST_IDENTIFICATION_2026_s*.md`, `TEST_RESULTS_2026.md` |
| Freshmen without such history | −0.08, −0.09 and −0.10 nats on the held-out seasons (intervals below zero); −0.04 and −0.01 on the test (intervals include zero) | the same `FIRST_RESULT_*` and `TEST_RESULTS_2026.md` |

The figure's rows average the two fits of a season player by player (`replication/abstract/figures/evidence_crps.csv` records every value plotted). Not covered by the release: the league and translation figures, which read the international RAPM and league databases, and the robustness runs noted under "Things the abstract had no room for". Not yet in a release: the November 2026 paired fits behind this page's 2021–22, 2022–23 and 2023–24 numbers and the candidate studies under "What we tried next"; the values plotted on this page are in [`replication/readme/evidence.csv`](replication/readme/evidence.csv), and their run files will be added to a release.

The abstract was written in September 2026, before the model's inputs were extended, from one or two fits per season. Its numbers for 2021–22 and 2022–23 (5.7× and 2.3×) are therefore not the ones at the top of this page (3.3× and 2.6×, four November fits each); the registered test is the same in both.

<details>
<summary><b>The abstract's evidence figure</b></summary>

<p align="center">
  <img src="assets/fig_model_evaluation_dark.png" alt="The abstract's figure: probability ratios per out-of-sample season (5.75× in 2021–22, 2.34× in 2022–23, 1.48× on the 2025–26 test) and CRPS improvement by statistic on the 2025–26 test, the model with against without post-NCAA data" width="760">
</p>

</details>

## People

Aaron John Danielson (Department of Computer Science, The University of Texas at Austin), Denis Beausoleil, Hasan Alanam.
Contact: aaron.danielson@austin.utexas.edu

<details>
<summary><b>How to cite</b></summary>

```bibtex
@misc{danielson2026futureprovespast,
  title        = {Future Proves Past: Learning Backward to Forecast International {NCAA} Recruits},
  author       = {Danielson, Aaron John and Beausoleil, Denis and Alanam, Hasan},
  year         = {2026},
  howpublished = {\url{https://github.com/aaronjdanielson/future_proves_past}},
  note         = {Code, data and saved models}
}
```

</details>
