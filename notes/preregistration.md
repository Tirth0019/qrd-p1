# P1 pre-registration

Fixed on 8 December 2026, before any model result was seen. The settings below are also in `config.yaml`, commit `9cef3c5`. Any later change is logged at the end of this note with its date and reason.

## Data
- NIFTY options (weekly, nearest expiry) and BANKNIFTY options (monthly, nearest expiry; the data holds monthly contracts only), one-minute bars, 1 Jan 2021 to 31 Jul 2026.
- Underlying: NIFTY-I and BANKNIFTY-I series (no volume; treated as spot index). India VIX, one-minute, rows flagged stale or filled dropped.
- Excluded: short sessions (Muhurat, special Saturdays, 24 Feb 2021 outage); BANKNIFTY days with fewer than 20 contracts (28 Mar to 30 Apr 2024 gap).
- Volume converted to lots by the lot size of each expiry, inferred from bar volumes and checked against NSE circulars. Nine NIFTY expiry days in Sep to Nov 2023 use the previous lot (50) and are flagged.
- Open interest and vendor IV: contract-level OI is sparse, but buckets almost always contain a contract that has it, so OI change and IV are about 98% covered at bucket level.
- A missing minute is zero volume. Bhavcopy check on a sample of 50 days, 1% tolerance.

## Buckets and targets
- Moneyness m = % distance of strike from the underlying at the start of the interval, positive = out of the money. ATM |m| <= 0.5; OTM1 0.5 < m <= 1.5; OTM2 1.5 < m <= 3.0. Calls and puts separate.
- 75 five-minute intervals per day. Targets per bucket and interval: log(1 + lots); volume-weighted Abdi-Ranaldo spread estimate as a fraction of price.

## Forecasting
- Horizons: 1, 3 and 6 intervals ahead (5, 15, 30 minutes).
- Baselines: last value; 20-day time-of-day curve, expiry and non-expiry days apart; HAR (previous interval, previous day mean, previous week mean).
- Model: LightGBM, one per market, target and horizon. Features known at the interval start only.
- Walk-forward: 12-month rolling train, retrained monthly, test months Jan 2022 to Jan 2026. Tuning only inside each training window.
- Holdout: Feb to Jul 2026, run once, from the commit tagged p1-frozen.
- Metrics: MAE and RMSE on log volume; MAE on spread. Diebold-Mariano with Newey-West errors, LightGBM against each baseline; Holm correction across markets, targets and horizons.
- RQ2: same models without signed-volume and OI-change features.

## Execution test
- Parent orders: strike nearest the money and strike nearest the OTM1 centre, fixed at decision time; buy and sell; 30- and 60-minute horizons; a start every 60 minutes; size 1% and 5% of the contract's 20-day average traded volume over the same horizon.
- Schedules: TWAP; static time-of-day curve; forecast (volume forecast for remaining intervals, re-planned each interval); oracle (realised volume, reported only as a bound).
- Fill rule: interval quantity split evenly across its minutes; fill at the bar's typical price; at most 10% of the minute's volume; untraded minutes fill nothing; unfilled quantity carries forward; any residual crosses in the last minute at the high (buy) or low (sell). Whole lots.
- Headline: mean absolute slippage and RMSE against the contract's realised horizon VWAP (typical-price proxy), bps and Rs per lot. Also: signed mean, implementation shortfall against arrival (last traded close before the decision), net cost after statutory charges, share filled by the final cross.
- Inference: paired differences per parent order, forecast minus each schedule; 95% intervals from a block bootstrap by trading day (2,000 reps).
- Sensitivities: 20% cap; secondary half-spread cost.
- No forecast or forecast-derived number enters any cost score.

## RQ4
- NIFTY only: weekly forecast error 12 weeks either side of the September 2025 move to Tuesday expiry; weeks until the error returns to its pre-break level.

## Changes after registration
- 8 Dec 2026: LightGBM objective (L1, absolute error), row sampling 0.8 and feature sampling 0.8 moved from code into config.yaml. These values were already in the code before any model ran; this records them and changes nothing.
- 8 Dec 2026: n_estimators raised from 500 to 2000, after the one-month sanity check (NIFTY, June 2022) showed the h=1 volume model stopping at 494 of 500 trees, i.e. capped rather than early-stopped. Decided before the full walk-forward run; no other setting changed. June 2022 is a walk-forward test month and is reported with all others.
- 8 Dec 2026: BANKNIFTY has no data for April 2024 (the 28 Mar to 30 Apr gap), so April 2024 has no test month and the May 2024 model had no early-stopping month. For that model only, early stopping uses the latest month with data (March 2024), which then leaves the fitting set. Found when the full run failed; NIFTY is unaffected and was not re-run.
- 9 Dec 2026, implementation details fixed after the walk-forward error figures were seen, but before any significance test or execution result:
  (a) Diebold–Mariano tests use the loss differential averaged per trading day across series and intervals, with Newey–West lags floor(4(T/100)^(2/9)).
  (b) Parent-order size uses the 20-day average traded lots of the same kind of contract (the strike chosen by the same rule on each earlier day, same start, horizon and type), since weekly contracts change every week. Calls and puts are both traded.
  (c) The forecast schedule uses the h=1, 3 and 6 forecasts for intervals 1, 2–3 and 4–6 ahead. Beyond 6 intervals it uses the time-of-day curve scaled by the forecast/curve ratio at the sixth interval, so it never uses information from after the decision time.
  (d) Statutory costs exclude brokerage. Child orders above the freeze limit would be split at the same price, which doesn't change fills in this model.
- 9 Dec 2026, RQ4 measurement rule, fixed before RQ4 was run: pre-break level = mean weekly MAE over the 12 weeks before 1 Sep 2025; band = that mean + 1 SD of those weeks. Degradation = mean MAE over the first 4 post-break weeks above the band; if not, RQ4 reports "no measurable degradation". Weeks to recover = weeks from the break to the start of the first 4-week window whose rolling-mean MAE stays inside the band for 4 consecutive windows. Reported for LightGBM and HAR, NIFTY volume, h = 1, 3, 6.
- 9 Dec 2026, exploratory analyses added after the walk-forward execution and bhavcopy results were seen. These are not pre-registered tests and are reported after the pre-registered results. (e) Sizing sensitivity: parent size from the 20-day median instead of the mean, because about 52% of BANKNIFTY quantity filled by the final cross under the mean rule. (f) Median absolute slippage (bps and Rs per lot) reported beside the means, because slippage is heavy-tailed. (g) Price validation against LastPric on UDiFF-format bhavcopy days, because the bhavcopy close is NSE's official closing price, not the last trade; the older format has no last-price column. (h) LightGBM gain importance on the last training window, descriptive only.
- 10 Dec 2026, after review by S. P. Singh and a further read-through: (i) RMSE, pre-registered, is now reported (Appendix C); for the BANKNIFTY spread the time-of-day curve has the lower RMSE. (ii) Results for the 1% and 5% order sizes are reported separately, as pre-registered. (iii) The pre-registered half-spread cost sensitivity was implemented and run on 10 Dec, after the primary execution results were known; walk-forward only, the holdout was not rerun. (iv) The bhavcopy sample is 45 days, not the 50 planned: the sampling rule as written draws three days per market and year plus the nine flagged days; reported as drawn. (v) The description of the execution result was corrected: mean absolute deviation from VWAP measures VWAP tracking, not cost. Signed deviation by side was added from existing outputs, without a rerun; it shows that the schedules fill below VWAP on average, so closer tracking helps sellers and costs buyers by similar amounts. No pre-registered number changed.
- 18 Dec 2026, wording only, no rerun: the RMSE pre-registered above is for volume; the spread RMSE in Appendix C is reported in addition. The fill rule rounds each minute's fill down to whole lots, as registered; the paper now says that a minute with fewer than ten lots traded fills nothing at the 10% cap. No number changed.
- 28 Dec 2026, exploratory robustness checks, specified before running and after the holdout; walk-forward months only, the holdout was not rerun, and no pre-registered result changes: (1) an execution schedule driven by the HAR forecasts, using the same rule as the LightGBM schedule, to separate the value of machine learning from that of any dynamic forecast; (2) ridge regression on the same features and walk-forward windows, with the penalty chosen on the last month of each training window; (3) the execution comparisons with a block bootstrap by trading week instead of by trading day; (4) NIFTY volume models retrained without the expiry-calendar features (day of week, days to expiry, expiry-day flag) for May to December 2025, with the pre-registered RQ4 rule applied; hypothesis: if those features cause LightGBM's larger error jump at the September 2025 change, the model without them jumps less, closer to HAR; (5) volume forecast error measured in lots as well as in logs.
- 29 Dec 2026, wording only, no rerun, after review by S. P. Singh: the HAR-schedule result is no longer described as showing that the gain comes from machine learning, because the static curve gives about three-quarters of the gain over TWAP; the RQ4 calendar-feature check is described as consistent with the explanation, not as proof; the error in lots is no longer called conservative, because a median forecast is the right target for absolute error; the statement that LightGBM's median error in lots is the lowest is removed, because the table does not show the benchmarks' medians; and the availability statement separates the frozen commit from later analyses. No number changed.
- 29 Dec 2026, wording only, no rerun: the abstract was shortened to fit the submission form's 300-word limit, in three places agreed with S. P. Singh: the sentence on replaying parent orders was restructured; "the shape alone, as in the static curve" became "the static curve's shape alone"; and the BANKNIFTY sentence became "On BANKNIFTY the forecast schedule beats TWAP but not the static curve." No number changed.
