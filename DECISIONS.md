# Analysis decisions (fixed before any strategy result)

These settings were committed **before any backtest was run on real data**; the git history
shows the order. They are not to be edited after results are seen. A change goes in the
[change log](#change-log) at the bottom, saying what changed, why, and which results had
already been seen. The original text stays.

**Status:** fixed by the author before any strategy result was computed.
Author sign-off: Praveen Kumar, 2 December 2026 (settings unchanged since 29 November 2026).

## What had already been seen
This is not a blind pre-registration. Before writing it we had looked at summary statistics
of the funding-rate series: mean, median, quantiles, yearly means, extremes, share of
positive values, share exactly at 0.01%, and lag-1 autocorrelation (0.84). The yearly means
show roughly what holding the position permanently would have earned before costs. The
thresholds and split below were chosen knowing this. No strategy, cost or walk-forward
result on real data had been computed. (The unit tests use synthetic data.)

## 1. Data
- Binance USDⓈ-M `BTCUSDT`, 8h funding, 2021-01-01 to 2026-10-31 inclusive (UTC), 6,390 rows.
- No observations are removed or winsorised, including extremes.

## 2. Costs
A position is long spot plus short perpetual, equal notional. Each entry and each exit trades
**both** legs. All trades are assumed to be taker (market) orders at the entry fee tier.

Cost of one position change, in bps of one leg's notional:
`spot fee + perp fee + 2 x slippage`

| Scenario | Spot fee | Perp fee | Slippage per leg | Per change | Round trip | What it represents |
|---|---|---|---|---|---|---|
| zero | 0 | 0 | 0 | 0 | 0 | gross, for decomposition only |
| legacy | 4 | 4 | 2 | 12 | 24 | the project's original default |
| discounted | 7.5 | 4.5 | 0.5 | 13 | 26 | taker fees paid in BNB, little slippage |
| **base** | **10** | **5** | **2** | **19** | **38** | **headline results** |
| stress | 10 | 5 | 5 | 25 | 50 | thin or fast markets |

**Fee sources** (read 2026-11-29):
- Spot, Regular User: 0.100% maker and taker; 0.075% paying with BNB.
  <https://www.binance.com/en/fee/trading>
- USDⓈ-M futures, Regular User: 0.02% maker, 0.05% taker, quoted in worked examples in the
  fee FAQ (updated 2026-05-01); 10% discount paying with BNB.
  <https://www.binance.com/en/support/faq/360033544231>. The live fee table did not load
  for automated reading, so **check it by hand**.
- These are present-day list prices applied to the whole 2021-2026 sample. We have not
  reconstructed the historical fee schedule or promotions.

**Slippage is an assumption, not a measurement.** He, Manela, Ross and von Wachter,
*Fundamentals of Perpetual Futures* (<https://arxiv.org/html/2212.06888v7>), report for the
Binance BTC perpetual a median daily effective spread of 0.11 bps (data to 2024-03-11) and,
in an order-book subsample, an average quoted spread of about 0.05 bps. That covers the
perpetual only, not spot, and a spread is not slippage: it ignores order size, latency and
stressed markets. 2 bps per leg is a deliberately cautious allowance; the `discounted` and
`stress` rows show how much it matters.

**Not modelled:** maker execution (cheaper, but fills are uncertain), VIP tiers, borrowing,
withdrawal or transfer fees, taxes.

## 3. Return on capital
Per unit of notional we assume **capital = 2.0**: 1.0 to buy spot and 1.0 posted as margin
for the short perpetual (1x leverage). All returns, costs and drawdowns are reported on this
capital. Scaling capital changes return and drawdown size but, with no interest on cash, not
the Sharpe ratio. 1x is conservative: a short at higher leverage needs less capital but is
liquidated by a smaller price rise. Liquidation and margin transfers are not modelled.
Capital is assumed to earn nothing while idle.

## 4. Strategy and thresholds
Hold the pair during period t if `funding[t-1] > threshold`, else hold nothing. The first
period of the sample is flat. Any open position is closed, and charged, at the end.

Thresholds per 8h (**6 trials**):

| 0 | 0.005% | 0.01% | 0.015% | 0.02% | 0.03% |
|---|---|---|---|---|---|

Reason: 0 means "hold while funding was positive"; 0.01% is the default interest component
in Binance's funding formula
(<https://www.binance.com/en/support/faq/360033525031>), so values above it indicate a
premium beyond the default; the others bracket it in round steps. No hysteresis, minimum
holding period or smoothing.

**Benchmark:** "always on" (enter once, hold, exit at the end). It is reported for
comparison and is never selected by the walk-forward.

## 5. Train/test split (walk-forward)
- Rolling train window: **1,095 periods (365 days)**. Test window: **270 periods (90 days)**.
  Step = test window.
- First out-of-sample period: 2022-01-01. The last test window may be shorter than 270, so
  that no data is dropped.
- Selection rule: the threshold with the highest net Sharpe ratio on the train window, using
  the same cost scenario as the evaluation. A threshold that never trades scores 0. Ties go
  to the lowest threshold.
- Positions and costs run **continuously** across test windows: a trade is charged only when
  the position actually changes.
- 2021 is used only for training, so it is absent from out-of-sample results.

## 6. Statistical tests
Headline series: **walk-forward out-of-sample net returns on capital, base costs.**

- **Block bootstrap:** moving blocks, 5,000 resamples, seed 0, 95% percentile intervals for
  annualised mean return and Sharpe ratio. Block length from the automatic rule of Politis
  and White (2004), with the correction of Patton, Politis and White (2009), computed on
  each series being resampled. Sensitivity: 0.5x and 2x that length, and 3, 21, 90, 270.
- **Effective sample size:** `n / tau`, with the integrated autocorrelation time `tau`
  estimated by Geyer's (1992) initial monotone sequence and `tau >= 1`, so that negative
  correlation never inflates the sample.
- **Bayesian mean:** normal-normal model using the effective sample size. Prior mean 0,
  prior standard deviation **10% per year** on capital (divided by 1,095 per period).
  Sensitivity: 3%, 30%, and the original code's 0.001 per period (about 110% per year).
- **Deflated Sharpe ratio:** applied to the best of the 6 thresholds over the full sample
  (base costs), with `n_trials = 6` and the variance of the 6 per-period Sharpe ratios.
  Sensitivity: `n_trials` of 7, 12, 24 and 100 (to allow for choices not counted in the
  grid), and effective instead of raw sample size. The out-of-sample series also gets a
  probabilistic Sharpe ratio against zero.
- **Cost sensitivity:** walk-forward repeated under every scenario in section 2.
- **Stress windows** (UTC, inclusive): May 2021 crash 05-10 to 05-31; Terra 2022-05-05 to
  2022-05-20; FTX 2022-11-06 to 2022-11-20; October 2025 crash 2025-10-08 to 2025-10-15.
  Plus a table by calendar year.

## 7. Proposed evidence bar
"Evidence of a positive mean return" would need **all** of these on base costs:
1. the 95% bootstrap interval for the out-of-sample mean lies above zero;
2. the posterior probability that the out-of-sample mean is positive is at least 0.95;
3. the deflated Sharpe ratio (`n_trials = 6`, effective sample size) is at least 0.95.

Passing would still **not** show an investable edge, because of section 8.

## 8. Known limits, stated in advance
- **Basis risk is not modelled.** Profit is funding minus costs; changes in the spot-perp
  price gap are ignored, and spot prices are not downloaded. Volatility and drawdowns are
  therefore understated and **Sharpe ratios are overstated, possibly by a large factor**.
  They are useful for comparing variants here, not against other strategies.
- **The hurdle tested is zero, not cash.** A real investor could earn interest on the same
  capital. No risk-free series is subtracted; doing so would make results look worse.
- One symbol on one exchange. Exchange failure, liquidation and auto-deleveraging risk are
  not modelled.
- Funding regimes change over time, so "the true mean return" may not be a constant. The
  bootstrap and Bayesian intervals assume the process is roughly stable.
- The deflated and probabilistic Sharpe formulas assume independent returns.

## Change log
_No changes._
