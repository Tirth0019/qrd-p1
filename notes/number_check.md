# Number check, 29 Dec 2026

Every number in the paper's prose (abstract, introduction, data, method, results, discussion,
conclusion) traced to the output file it comes from. Tables are built by
`scripts/13_latex_tables.py` straight from `outputs/`, so they are not listed. Values were
recomputed from the files; "ok" = the text matches after rounding.

| Claim in the text | Source (outputs/tables/ unless stated) | Value in file | Status |
|---|---|---|---|
| LightGBM vs best baseline, volume 13–24% (5 min 13–15, 15 min 18–20, 30 min 23–24) | forecast_dm.csv, RQ1 best_baseline rows, 1 − rel_mae | NIFTY 15.2 / 19.7 / 23.7; BANKNIFTY 13.4 / 18.3 / 23.1 | ok |
| Spread 6–19% (NIFTY 14–19, BANKNIFTY 6–7); all 12 Holm-significant | forecast_dm.csv | NIFTY 19.3 / 16.1 / 13.9; BANKNIFTY 7.1 / 6.5 / 6.4; all p_holm < 0.001 | ok |
| Order flow ~1%, significant at 5–15 min volume both markets and NIFTY spread 5 min | forecast_dm.csv, RQ2 rows | rises 1.14 / 0.22 / 0.14 (N vol), 1.14 / 0.75 / 1.24 (BN vol); p_holm < 0.05 for N vol 1,3, BN vol 1,3, N spread 1 | ok |
| BANKNIFTY order flow "near 1%, not significant at 30 min" | forecast_dm.csv | 1.24%, p_holm 0.11 | ok |
| BANKNIFTY spread RMSE: tod 136 vs LightGBM 149–157 | forecast_mae.csv, rmse | 135.5 vs 149.4 / 154.7 / 156.8 | ok |
| Importance: order flow 1.5–5%, recent liquidity ~70% (volume), NIFTY volume calendar + tod 18% | importance.csv | 1.5–5.0; 70.3 / 71.2; 10.5 + 7.2 = 17.7 | ok |
| Mean abs. deviation 230–260 bps, medians about half | exec_summary_cap10.csv | means 233–259 (N), 239–245 (BN); medians 109–140 | ok |
| NIFTY forecast − TWAP 26, − static 6 bps; capture 16% ("a sixth") | exec_paired_cap10.csv; exec_summary_cap10.csv | −26.16, −6.41; (259.17 − 233.01)/(259.17 − 99.81) = 16.4% | ok |
| Static curve gives ~three-quarters of the gain; LightGBM adds 6 | exec_summary_cap10.csv | (259.17 − 239.41)/(259.17 − 233.01) = 0.755 | ok |
| BANKNIFTY − TWAP 6, − static 0.6 n.s. | exec_paired_cap10.csv | −6.13; −0.57 [−1.92, 0.92] | ok |
| By size: NIFTY vs static 7–11 at 1%, 3–5 at 5%; BANKNIFTY vs static n.s. everywhere | exec_paired_by_size_cap10.csv | 7.2, 10.8; 3.0, 4.7; all BN static CIs include 0 | ok |
| By side: costs NIFTY buyers 8.7, saves sellers 9.7; signed 16.3 vs 16.8 | exec_cuts_cap10.csv (order-weighted); exec_summary_cap10.csv | +8.74, −9.69; 16.32, 16.80 | ok |
| Half-spread: +0.65 / +0.32 vs TWAP, +0.26 / 0 vs static; levels 77 / 33 | exec_paired_hs_cap10.csv; exec_summary_cap10.csv | 0.648, 0.325, 0.259, 0.010; 77.1, 32.7 | ok |
| Final cross ~half BANKNIFTY, 10% NIFTY; oracle 51% | exec_summary_cap10.csv | 0.516, 0.097, oracle 0.511 | ok |
| 20% cap: same pattern | exec_paired_cap20.csv | N static −8.01 [−9.85, −6.26]; BN static −0.86 [−2.21, 0.65] | ok |
| Median sizing: cross 17%, BANKNIFTY vs static 2.7 bps, CI excludes 0 | exec_summary_cap10_median.csv; exec_paired_cap10_median.csv | 0.167; −2.68 [−4.14, −1.12] | ok |
| RQ4: LightGBM +9–11%, HAR +5–8%; recover 2–3 weeks (HAR 0–2) | rq4.csv | 9.15 / 10.61 / 10.42; 5.03 / 7.29 / 7.82; 3,3,2 / 0,2,1 | ok |
| HAR-driven schedule: −0.5 [−2.5, 1.6] N, 1.1 [−0.1, 2.5] BN vs TWAP; +19.3, +6.7 vs static; LightGBM beats it by 25.7, 7.2 | rob_har_paired.csv | −0.46 [−2.50, 1.62]; 1.10 [−0.14, 2.45]; 19.30, 6.67; −25.70, −7.23 | ok |
| Ridge: beats best baseline 8–17% (volume); LightGBM beats ridge 6–11% (volume), 5–16% (spread); NIFTY spread 15/30 min ridge n.s.; 0.383 vs 0.384 | rob_ridge.csv; forecast_mae.csv | 8.2–17.2; 5.6–11.1; 4.8–15.6; p_holm 0.19, 0.51; 0.3829 vs 0.3838 | ok |
| Weekly bootstrap width 0.64–1.36; BANKNIFTY static [−1.9, 0.9] | rob_weekly.csv | 0.640–1.356; [−1.91, 0.89] | ok |
| No-calendar: 10.6, 10.4 → 9.0, 7.0; HAR 7.3, 7.8; 5 min 9.5 vs 9.1 | rob_rq4_nocal.csv | 10.61, 10.42 → 9.03, 7.02; 7.29, 7.82; 9.55 vs 9.15 | ok |
| Error in lots: 15–23% (N), 8–28% (BN); 28–36% and 31–40% of mean lots | rob_level.csv | 14.9 / 23.4 / 18.4; 7.9 / 18.9 / 28.3; 27.8–35.8; 30.9–39.6 | ok |
| Holdout volume 19–29% (N), 16–26% (BN); spread 11–15%, 6–7%; all Holm-significant | outputs/holdout/tables/forecast_mae.csv, forecast_dm.csv | 19.3–29.0; 16.5–25.8; 11.0–15.2; 6.0–6.5; p_holm < 1e-8 | ok |
| Holdout NIFTY −33.9 [26.8, 41.6], −10.1 [6.6, 13.7], capture 22%; BANKNIFTY −12.5 [9.7, 15.6], −1.8 [−0.8, 4.2]; capture 20%; 23,616 orders, 123 days | outputs/holdout/tables/exec_paired.csv, exec_summary.csv | as stated; 21.7%, 19.8% | ok |
| Holdout final cross 33% vs 52%; costs 11.0 vs 9.1 | outputs/holdout/tables/exec_summary.csv; exec_summary_cap10.csv | 0.328 vs 0.516; 11.03 vs 9.14 | ok |
| Bhavcopy: lots 99.6% N, 98.4% BN, flagged days 99.0%, BN 2021 94.7%; last price 84% / 90% over 8 days | bhavcopy_summary.csv | as stated | ok |
| 1,375 NIFTY and 1,347 BANKNIFTY days; 9 lot-fixed days; 7 short sessions | panel/*_days.csv (Quant_data) | 1375; 1353 ok − 6 with < 20 contracts = 1347; 9; 7 | ok |
| ATM / OTM1 / OTM2 share of NIFTY volume | density_NIFTY.txt (calls + puts) | 50.0 / 24.5 / 14.0 | **corrected 49 / 25 / 14 → 50 / 24 / 14** |

Not traceable to an output file, checked separately: dates of NSE rule changes and circulars
(ref/sources.md), configuration values (config.yaml), the number of test months (49 NIFTY,
48 BANKNIFTY: 1,006 and 978 test days in forecast_mae.csv row counts).
