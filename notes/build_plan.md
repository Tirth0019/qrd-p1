# P1 Two-Day Build Plan (8–9 Dec)

Dec 8, 2026 · @Tirth

## Ground rules

All P1 research finishes by midnight on 9 December: data built, models run, execution test done and holdout run once. Writing runs 10 to 19 December. That is about 28 working hours, so the scope is cut to what answers RQ1 to RQ3 cleanly.

**Kept**

- NIFTY as the main market, BANKNIFTY run with the same code if time allows
- Targets: volume in lots, and the Abdi–Ranaldo spread estimate
- Baselines: last value, 20-day time-of-day curve, HAR
- LightGBM walk-forward, retrained monthly; holdout February to July 2026 run once
- Execution test: TWAP, static curve, forecast and oracle schedules, 10% cap
- Dated tables for lot sizes and statutory costs

**Cut or reduced**

- GRU dropped
- Horizons 1, 3 and 6 intervals (5, 15 and 30 minutes), not all six
- Parent orders: 30- and 60-minute horizons, starts every hour, sizes 1% and 5%
- Sensitivities: the 20% cap only
- RQ4: one break only, the September 2025 move to Tuesday expiry
- Bhavcopy check on a sample of 50 days
- Freeze-limit table only if a parent order could exceed it, which at these sizes is unlikely

**How it runs**

Each block names one script. Ask Claude for it at the start of the block, run it in `C:\Users\user\Quant_data`, and send back the printed summary. Long runs go in the background while you do the next block's reading or tables.

## Data findings and decisions

The panel is built: 1,375 usable NIFTY days and 1,353 usable BANKNIFTY days, January 2021 to July 2026. These decisions follow from it and go into the paper's data section.

| Finding | Decision |
| --- | --- |
| Inferred lot sizes match NSE's changes on both markets, contract by contract | Lot taken per expiry from the data; each change cited from its circular in `ref/lot_sizes.csv` |
| 9 NIFTY expiry days (Sep–Nov 2023) infer lot 1 | Lot 50 used, flagged `lot_fixed`, tested in the bhavcopy check |
| BANKNIFTY data holds monthly contracts only, the whole sample | BANKNIFTY is the monthly-cycle comparison; its weekly-to-monthly break leaves RQ4 |
| BANKNIFTY 28 Mar–30 Apr 2024 and a few roll days missing | Days with fewer than 20 contracts dropped; reported as a gap |
| NIFTY-I and BANKNIFTY-I have no volume or OI | Treated as the spot index for moneyness; Scope v2 wording corrected |
| 7 short sessions per market (Muhurat, special Saturdays, 24 Feb 2021 outage) | Excluded |
| Trade density: every 0.25% band out to 6% OTM trades about once per interval; ITM thins past 1% | Buckets kept at the defaults for both markets: ATM within 0.5%, OTM1 0.5–1.5%, OTM2 1.5–3.0%; ITM beyond 0.5% left out |

With these edges, ATM carries about 49% of nearest-expiry lots on NIFTY, OTM1 about 25% and OTM2 about 14%. BANKNIFTY is similar.

## Repo structure

Code lives in its own Git repo; the data stays in `C:\Users\user\Quant_data` and is never committed. One config file holds every choice, so the pre-registration note and the code can't drift apart.

```text
qrd-p1/
├─ README.md               how to run, in order
├─ requirements.txt        pandas, pyarrow, numpy, lightgbm, statsmodels, scipy, matplotlib, pyyaml, pytest
├─ config.yaml             data_dir, edges, horizons, splits, caps, sizes, seeds, holdout dates
├─ .gitignore              outputs/, *.parquet, .kite_access_token
├─ ref/                    in Git, every row cites its source
│  ├─ lot_sizes.csv        date_from, market, lot, circular
│  ├─ costs.csv            date_from, stt_sell, stt_exercise, exch_charge, sebi_fee, stamp, gst, source
│  └─ sessions.csv         excluded days and why
├─ notes/
│  ├─ preregistration.md   fixed before any model result
│  ├─ data_quality.md      days used and dropped, bhavcopy pass rate
│  └─ results_log.md       headline number per RQ + the file it comes from
├─ src/p1/
│  ├─ config.py            loads config.yaml
│  ├─ io.py                read panel, targets, VIX, ref tables
│  ├─ panel.py             build_panel.py, unchanged
│  ├─ targets.py           build_targets.py
│  ├─ features.py          lags, calendar, underlying, VIX, signed flow, OI change, IV
│  ├─ splits.py            walk-forward months and the holdout
│  ├─ baselines.py         last value, time-of-day curve, HAR
│  ├─ models.py            LightGBM train and predict, per month
│  ├─ evaluate.py          MAE, RMSE, Diebold–Mariano, Holm
│  ├─ execution/
│  │  ├─ orders.py         parent-order generator
│  │  ├─ schedules.py      TWAP, static, forecast, oracle
│  │  ├─ fills.py          minute fill rule, cap, carry-over, final cross
│  │  ├─ costs.py          statutory costs by trade date
│  │  └─ score.py          slippage, shortfall, bootstrap
│  ├─ rq4.py               error around the September 2025 break
│  └─ report.py            tables to CSV and Markdown, figures to PNG
├─ scripts/                one command per step, run in order
│  ├─ 01_build_panel.py
│  ├─ 02_build_targets.py
│  ├─ 03_build_features.py
│  ├─ 04_baselines.py
│  ├─ 05_train_lgbm.py      --ablation for RQ2
│  ├─ 06_evaluate.py
│  ├─ 07_execution.py       --cap 0.10 or 0.20
│  ├─ 08_rq4.py
│  ├─ 09_holdout.py         refuses to run unless HEAD is tagged p1-frozen
│  └─ 10_export.py
├─ tests/
│  ├─ test_leakage.py      no feature uses data at or after the interval start
│  ├─ test_fills.py        toy day with hand-computed fills
│  ├─ test_schedules.py    quantities sum to the parent, whole lots
│  └─ test_costs.py        a known trade priced by hand
└─ outputs/                not in Git
   ├─ forecasts/  execution/  tables/  figures/  logs/
```

The two scripts already written become `src/p1/panel.py` and `src/p1/targets.py`; their outputs stay where they are, in `Quant_data`.

## Metrics

Every number the paper reports comes from one of these, written by `scripts/10_export.py` into `outputs/tables/`.

| Group | Metric | Unit | Cut by |
| --- | --- | --- | --- |
| Data quality | Days used and dropped, by reason | days | market, year |
| Data quality | Bhavcopy match rate within 1% | % of contract-days | market, year, lot\_fixed |
| Data quality | Empty bucket-intervals | % | market, bucket, expiry day |
| Forecast (RQ1) | MAE and RMSE on log(1 + lots) | log points | market, horizon, bucket, expiry day |
| Forecast (RQ1) | MAE on spread estimate | bps of price | market, horizon, bucket |
| Forecast (RQ1) | Relative MAE: LightGBM over each baseline | ratio | market, horizon |
| Forecast (RQ1) | Diebold–Mariano statistic and Holm-adjusted p-value | — | model pair, market, horizon |
| Order flow (RQ2) | MAE change from removing signed flow and OI change | log points | market, horizon |
| Execution (RQ3) | Mean absolute slippage against horizon VWAP | bps and ₹ per lot | schedule, market, size, horizon, side, bucket |
| Execution (RQ3) | RMSE and signed mean of slippage | bps | schedule |
| Execution (RQ3) | Implementation shortfall against arrival | bps and ₹ per lot | schedule |
| Execution (RQ3) | Net cost after statutory charges | ₹ per lot | schedule, side |
| Execution (RQ3) | Share of quantity filled by the final cross | % | schedule, size |
| Execution (RQ3) | Paired difference, forecast minus each schedule, with 95% block-bootstrap interval | bps | market, size, horizon |
| Execution (RQ3) | Oracle gap: how much of the TWAP-to-oracle gain the forecast captures | % | market |
| Regime (RQ4) | Weekly MAE before and after September 2025; weeks to recover | log points, weeks | NIFTY |
| Holdout | All RQ1 and RQ3 headline metrics, February to July 2026 | as above | market |

## Day 1, 8 December (re-timed from 16:00)

The panel block is done. Day 1 still ends with the forecast models running overnight.

- [x] Panel built: 1,375 NIFTY and 1,353 BANKNIFTY days
- [x] Trade density checked; bucket edges set

### 16:00–16:45 · Repo setup

- [ ] Create `qrd-p1/` with the structure above; `git init`
- [ ] Copy `build_panel.py` and `build_targets.py` into `src/p1/`; write `config.yaml` with `data_dir: C:/Users/user/Quant_data`
- [ ] `pip install lightgbm statsmodels scipy matplotlib pyyaml pytest`
- [ ] First commit

### 16:45–17:45 · Targets and reference tables

- [ ] `python build_targets.py` (default edges); send Claude `targets_*_summary.txt`
- [ ] While it runs: `ref/lot_sizes.csv` from the inferred lot changes plus their circulars; start `ref/costs.csv`

### 17:45–18:15 · Pre-registration note

- [ ] `notes/preregistration.md` from `config.yaml`; commit it; send it to Surya

### 18:15–18:45 · Break

### 18:45–21:30 · Features, splits, baselines

- [ ] `03_build_features.py`; `test_leakage.py` passes
- [ ] `splits.py`: 12-month rolling train, monthly test, January 2022 to January 2026; holdout February to July 2026 locked
- [ ] `04_baselines.py`: last value, time-of-day curve, HAR for every test month

### 21:30–23:30 · LightGBM

- [ ] `05_train_lgbm.py` on one test month; compare with the baselines
- [ ] Launch the full run overnight, NIFTY then BANKNIFTY, then `--ablation`

### 23:30–00:30 · Background checks, then sleep

- [ ] Bhavcopy check on 50 sampled days, including the 9 `lot_fixed` days
- [ ] Finish `ref/costs.csv`; commit

## Day 2, 9 December: evaluation, execution test, holdout

Day 2 ends with the holdout run once and every result table exported. The execution engine must be tested by 14:00.

### 08:30–10:30 · Forecast evaluation (RQ1, RQ2)

- [ ] Script `evaluate.py`: MAE on log volume and on the spread estimate, by market, horizon, bucket, and expiry day versus other days
- [ ] Diebold–Mariano tests with Newey–West errors, LightGBM against each baseline, Holm-corrected
- [ ] RQ2: compare full models with the ablation
- [ ] Decide: keep "order flow" in the title only if signed flow helps

Output: forecast tables 1 to 3.

### 10:30–14:00 · Execution engine

- [ ] Script `execution.py`: parent orders (ATM contract and one OTM bucket centre; buy and sell; 30 and 60 minutes; hourly starts; 1% and 5% of past 20-day volume)
- [ ] Four schedules: TWAP, static curve, forecast (re-planned each interval), oracle
- [ ] Fill rule: even split across the interval's minutes, typical price, 10% cap, zero fill on untraded minutes, carry-over, final cross at high or low
- [ ] Whole lots, costs from `ref_costs.csv` by trade date
- [ ] Unit tests on a toy day where the right answer is known by hand

Output: an engine that passes the toy tests.

### 14:00–14:30 · Break

### 14:30–17:30 · Execution test (RQ3)

- [ ] Run on all walk-forward months for NIFTY, then BANKNIFTY
- [ ] Scores per order: slippage against VWAP (mean absolute, RMSE, signed mean), implementation shortfall against arrival, net of costs, share filled by the final cross
- [ ] Paired differences, forecast against each schedule; block bootstrap by trading day
- [ ] Breakdowns by moneyness, horizon, size, side, expiry day
- [ ] Sensitivity: 20% cap; secondary half-spread cost

Output: execution tables 4 and 5.

### 17:30–18:00 · Break

### 18:00–19:30 · Regime break (RQ4)

- [ ] Forecast error by week around September 2025 (Tuesday expiry): does the model trained before it degrade, and how many weeks until it recovers?
- [ ] BANKNIFTY has no weekly-to-monthly break in this data (monthly only), so RQ4 is NIFTY only

Output: one figure and one paragraph of numbers.

### 19:30–20:30 · Freeze and holdout

- [ ] Commit all code and configs with Git, and tag the commit `p1-frozen`
- [ ] Run the February to July 2026 holdout once: forecasts and execution test
- [ ] Record the results as they come, with no changes afterwards

### 20:30–23:30 · Export for writing

- [ ] Script `export_results.py`: every table as CSV and Markdown, figures as PNG, in `results\`
- [ ] A one-page results log: the headline numbers for each RQ, with the file each comes from
- [ ] Send Surya the results log and update the research data list in the sign-off doc

## Checkpoints and fallbacks

At each checkpoint, if the work isn't done, take the fallback straight away instead of working late into the next block.

| Checkpoint | Must be done | If not, fallback |
| --- | --- | --- |
| 8 Dec 13:00 | Panel built for NIFTY | Build NIFTY only, 2023 to July 2026; BANKNIFTY becomes a robustness note |
| 8 Dec 17:00 | Targets and buckets | Use fixed buckets: ATM within 0.5%, OTM 0.5–1.5% and 1.5–3% |
| 8 Dec 23:30 | LightGBM running overnight | Horizons 1 and 6 only; volume target only, spread as a secondary table |
| 9 Dec 14:00 | Execution engine passes toy tests | Drop the oracle schedule and the OTM contract; ATM only |
| 9 Dec 17:30 | Execution tables | Bootstrap on NIFTY only; BANKNIFTY reported without intervals |
| 9 Dec 20:30 | Holdout run | Run forecasts only on the holdout; execution on the holdout is reported as pending |

RQ4 is the first thing to drop if Day 2 runs late. RQ1 to RQ3 are the paper.

Two 15-hour days are a lot. Sleep about six hours between them, since a mistake in the execution engine at 2 a.m. costs more than the hour saved.

## Hand-off to writing

By midnight on 9 December, these must exist so writing can start on 10 December:

- [ ] `panel\` and `ref_*.csv`, with the circulars cited
- [ ] Pre-registration note sent to Surya (8 Dec)
- [ ] Forecast tables: MAE by market, horizon and bucket; Diebold–Mariano results; RQ2 ablation
- [ ] Execution tables: cost by schedule with bootstrap intervals; breakdowns; 20% cap sensitivity
- [ ] Holdout results, run once, from the tagged commit
- [ ] RQ4 figure, or a note that it was dropped
- [ ] Data-quality numbers for the paper: days used, days dropped and why, bhavcopy pass rate, empty-interval shares
- [ ] Results log sent to Surya

The writing plan in the sign-off doc then applies: draft to Surya on 18 or 19 December, submit 20 December.
