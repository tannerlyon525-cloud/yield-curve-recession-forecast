# Yield-curve recession forecast: research note
**Tanner Lyon · UC Berkeley · data as of 2026-12-08**

## Bottom line
**As of 2026-12-08 (latest daily FRED observation; forecast origin November 2026, the last complete month), the NY Fed-style probit puts the probability that a US recession starts within the next 12 months at 16.0%.** The 10y-3m spread averaged +0.67 pp in November 2026 (latest daily T10Y3M: +0.64 pp on 2026-12-08). The four-predictor probit gives 12.8%, the random forest 8.0% and gradient boosting 7.9%. For reference, a recession began within 12 months of 14.6% of all expansion months in the training data, so the curve is **not** currently flashing an elevated risk.

1. **The term spread ranks months well out of sample.** Scored from 1990-01 to 2025-11 (395 monthly forecasts, 43 of them followed by a recession within 12 months, across four recessions: 1990, 2001, 2008, 2020), the simple probit has AUC **0.86** (95% block-bootstrap CI 0.75-0.97).
2. **Over the full sample nothing I added beat it.** Probit, logit, random forest and gradient boosting on four predictors (spread, Baa credit spread, Sahm gap, excess bond premium) scored AUC 0.84 / 0.83 / 0.82 / 0.80 (probit / logit / RF / GBM) against 0.86. Through 2018 the four-predictor probit was slightly *better* than the spread alone (AUC 0.93 vs 0.92; Brier 0.055 vs 0.066), then lost that edge after 2019: in the 20 months after the 2020 recession ended (May 2020 to December 2021) the Sahm gap was still huge, and the four-predictor probit's Brier there is 0.394 against 0.023 for the spread-only probit. The bootstrap intervals overlap heavily; with four recessions out of sample this is a statement about what the data cannot distinguish, not proof that the extra predictors are useless.
3. **The probabilities are overconfident and the 2022-24 inversion is why.** Before 2022 the primary probit beat the base-rate forecast on Brier score by 41% (Brier 0.069 vs 0.118). Over the full sample it is *worse* than the base rate (0.120 vs 0.107), because the curve inverted deeply in 2022-24 and no NBER recession followed (as of 2026-12-08). The calibration slope is 0.37 (1.00 = perfectly calibrated).
4. **Current reading:** 16.0% (probit), range 7.9%-16.0% across the six models.

![Spread and probability](../figures/01_spread_and_probability.png)

## Approach
**Target.** `y(t) = 1` if the NBER recession indicator (FRED `USREC`) equals 1 in *any* of months t+1 ... t+12, evaluated only for origin months t that are not already in a recession. This is "will a recession start within a year", the practitioner version of the NY Fed model. The NY Fed's own target is a recession *exactly* at t+12; that variant is reported under robustness.

**Predictors (all at the origin month).** 10-year minus 3-month spread (`T10Y3M`, monthly mean of daily values; spliced with `GS10 - TB3MS` before FRED's 1982 start), 10-year minus 2-year spread (`T10Y2Y`, from 1976), Moody's Baa minus 10-year Treasury (`BAA10Y`, spliced with `BAA - GS10` before 1986), the Sahm-rule gap (3-month average unemployment minus its minimum over the previous 12 months, computed from `UNRATE`), and the Gilchrist-Zakrajsek excess bond premium (Federal Reserve Board). Unemployment and EBP are published after month-end, so they enter with a **one-month lag**.

**Models.** (1) Probit on the 10y-3m spread alone, the NY Fed specification. (2) Probit on the 10y-2y spread. (3) Probit and (4) logit on the four predictors. (5) Random forest and (6) gradient boosting on the same four predictors. A climatology benchmark (training-sample base rate) is the reference for Brier skill. Hyper-parameters are fixed in `src/config.py` before any out-of-sample scoring and are not tuned.

**Strictly out-of-sample, expanding window.** For each month t from January 1990, every model is re-estimated using only rows s with s + 12 <= t, i.e. rows whose 12-month label had already been fully observed by t (an embargo equal to the horizon, so no training label overlaps the forecast month). The estimated model scores month t. A unit test scrambles all data after t and checks that the forecast at t does not change. Models are compared on exactly the same 395 months. Origins in the last 12 months have no label yet and are not scored.

**Metrics.** AUC (ranking), Brier score (probability accuracy; lower is better), Brier skill vs the climatology forecast, log loss, and a calibration chart with five equal-count bins plus a logistic recalibration slope. Because the label looks 12 months ahead, consecutive months are strongly dependent and there are only four recessions out of sample, so confidence intervals come from a **moving-block bootstrap** (24-month blocks, 2,000 resamples), and in-sample probit standard errors are Newey-West (HAC, 12 lags).

## Out-of-sample results
| Model | AUC | AUC 95% CI | Brier | Brier 95% CI | Brier skill vs base rate | Log loss | Months | Months followed by recession |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Probit, 10y-3m (NY Fed-style) | 0.864 | [0.75, 0.97] | 0.120 | [0.04, 0.21] | -12% | 0.421 | 395 | 43 |
| Probit, 10y-2y | 0.796 | [0.66, 0.92] | 0.109 | [0.04, 0.18] | -2% | 0.343 | 395 | 43 |
| Probit, 4 predictors | 0.836 | [0.70, 0.95] | 0.134 | [0.05, 0.24] | -26% | 0.529 | 395 | 43 |
| Logit, 4 predictors | 0.834 | [0.70, 0.95] | 0.136 | [0.05, 0.24] | -28% | 0.515 | 395 | 43 |
| Random forest, 4 predictors | 0.818 | [0.70, 0.95] | 0.129 | [0.05, 0.20] | -21% | 0.369 | 395 | 43 |
| Gradient boosting, 4 predictors | 0.797 | [0.67, 0.93] | 0.171 | [0.06, 0.28] | -60% | 0.565 | 395 | 43 |
| Climatology (base rate) | n/a | n/a | 0.107 | [0.05, 0.16] | +0% | 0.377 | 395 | 43 |

Before the 2022-24 inversion (origins through December 2021):

| Model | AUC | Brier | Brier skill vs base rate | Log loss | Months | Months followed by recession |
|---|---:|---:|---:|---:|---:|---:|
| Probit, 10y-3m (NY Fed-style) | 0.933 | 0.069 | +41% | 0.212 | 348 | 43 |
| Probit, 10y-2y | 0.869 | 0.084 | +29% | 0.277 | 348 | 43 |
| Probit, 4 predictors | 0.908 | 0.088 | +25% | 0.343 | 348 | 43 |
| Logit, 4 predictors | 0.907 | 0.089 | +25% | 0.333 | 348 | 43 |
| Random forest, 4 predictors | 0.900 | 0.083 | +30% | 0.252 | 348 | 43 |
| Gradient boosting, 4 predictors | 0.883 | 0.109 | +8% | 0.335 | 348 | 43 |
| Climatology (base rate) | n/a | 0.118 | +0% | 0.405 | 348 | 43 |

![Scores](../figures/05_scores.png)

![Calibration](../figures/04_calibration.png)

## What the 2022-24 inversion implies
The 10y-3m spread first averaged below zero in **November 2022** (first inverted trading day 2022-10-18) and stayed inverted for **25 months** through November 2024. The deepest daily reading was **-1.89 pp on 2023-05-04**. The out-of-sample probit rose above 50% in October 2022, peaked at 99.9% in May 2023, and stayed above 50% for **26 months** (above 90% for 16). **As of 2026-12-08 the NBER has not dated any recession beginning after 2020** (USREC is 0 through 2026-11). That is 48 months after the first inversion; the longest lag from first inversion to recession start in the sample was 17 months.

**What it implies, in order of how well the data support it:**

- *The model was overconfident, and that is a measurable fact, not an opinion.* Origins from January 2022 to the last labelled month (all followed by no recession) have a Brier score of 0.495 for the primary probit against 0.024 for the base rate. Adding the credit spread, Sahm gap and excess bond premium did not fix this (0.480 for the four-predictor probit, 0.631 for gradient boosting), because a spread of -1.73 pp (monthly average, May 2023) dominates every specification.
- *The other warning lights stayed quiet.* The credit spread peaked at 2.32 pp (July 2022) and the excess bond premium peaked at +0.26 (November 2023). The Sahm gap peaked at 0.57 pp on August 2024 unemployment data (the model sees it one month later), i.e. it crossed the 0.5 pp trigger once, and no recession was dated.
- *History is thin where it matters.* 10 inversion episodes of three months or more since 1966 have had time to resolve; 8 were followed by a recession starting within 24 months, with lags of 6-17 months (median 10). The exceptions, by first month of inversion, are 1966-09 and 2022-11. The probit's slope at deep inversions is pinned down by a handful of episodes (1973, 1978-80, 1980-81), which is why a -1.73 pp reading produced probabilities near 100%.
- *Two readings the data cannot separate yet.* Either this is a false positive of the type 1966 was (a soft landing), or the lag is unusually long. With one episode, I cannot tell the two apart. The current 16.0% says the curve itself is no longer signalling, not that a delayed recession has been ruled out. NBER dating also arrives with a lag of up to roughly a year, so the final months of labels are provisional.
- *Hypotheses I did not test.* Explanations commonly offered include inversion driven by rapid policy-rate increases at the short end rather than by expected cuts, a compressed term premium on the 10-year, and unusually resilient labour and corporate balance sheets. A near-term forward spread (Engstrom and Sharpe, 2019) is one candidate fix; it needs data this project does not use.

**Practical takeaway:** treat the yield-curve probability as one input on the *direction* of recession risk, not as a timing tool. In this episode it stayed above 50% for 26 months without a recession, after beating the base rate by 41% on Brier score through 2021.

![2022-24](../figures/06_inversion_2022_2024.png)

## Current reading
| Model | P(recession within 12m) | Training months |
|---|---:|---:|
| Probit, 10y-3m (NY Fed-style) | 16.0% | 560 |
| Probit, 10y-2y | 15.9% | 536 |
| Probit, 4 predictors | 12.8% | 560 |
| Logit, 4 predictors | 12.6% | 560 |
| Random forest, 4 predictors | 8.0% | 560 |
| Gradient boosting, 4 predictors | 7.9% | 560 |

![Current](../figures/08_current_probability.png)

## Robustness and caveats
| Variant | Model | AUC | Brier | Base-rate Brier | Months | Positive months |
|---|---:|---:|---:|---:|---:|---:|
| Baseline definition (any recession in t+1..t+12, embargo 12m) | Probit, 10y-3m (NY Fed-style) | 0.864 | 0.120 | 0.107 | 395 | 43 |
| Baseline definition (any recession in t+1..t+12, embargo 12m) | Probit, 4 predictors | 0.836 | 0.134 | 0.107 | 395 | 43 |
| Embargo 24m (assume NBER dating lag of two years) | Probit, 10y-3m (NY Fed-style) | 0.866 | 0.125 | 0.106 | 395 | 43 |
| Embargo 24m (assume NBER dating lag of two years) | Probit, 4 predictors | 0.855 | 0.131 | 0.106 | 395 | 43 |
| NY Fed target: recession exactly at t+12, all months | Probit, 10y-3m (NY Fed-style) | 0.747 | 0.081 | 0.075 | 431 | 31 |
| NY Fed target: recession exactly at t+12, all months | Probit, 4 predictors | 0.730 | 0.078 | 0.075 | 431 | 31 |
| Long sample: spread-only probit trained from 1953, scored from 1970 | Probit: 10y-3m spread, trained from 1953 | 0.889 | 0.103 | 0.121 | 492 | 60 |

- **Four out-of-sample recessions.** 1990, 2001, 2008 and 2020 (the last caused by an exogenous shock). Every number here has wide uncertainty; the bootstrap intervals show it.
- **Not real-time data.** FRED series are today's vintages. Unemployment is lightly revised, and the NBER dates recessions months after the fact; the embargo and the 24-month variant partly address, but do not remove, that. Recession status of the origin month (used to filter the sample) is also known only with a lag in real time.
- **Spliced history.** Before 1982 the 10y-3m spread uses `GS10 - TB3MS`; over the 539-month overlap it differs from `T10Y3M` by 0.12 pp on average (correlation 0.996). The pre-1986 credit spread uses `BAA - GS10` (mean absolute gap 0.003 pp).
- **Sahm rule reproduced, not downloaded.** My calculation differs from FRED's real-time `SAHMREALTIME` by at most 0.37 pp (0.048 on average; later unemployment revisions). The BLS never published October 2025 unemployment; I average the available months in that window.
- **Overlapping labels.** Pseudo-R2 and t-statistics from overlapping 12-month labels are not independent evidence; HAC errors are reported for the probit.
- **No trading claim.** This forecasts recession risk, not asset returns.
- Educational research; not investment advice.

Snapshot fetched 2026-12-08T22:36:25-08:00 (America/Los_Angeles). Last observations: T10Y3M/T10Y2Y 2026-12-08, USREC 2026-11, UNRATE 2026-11, excess bond premium 2026-10.
