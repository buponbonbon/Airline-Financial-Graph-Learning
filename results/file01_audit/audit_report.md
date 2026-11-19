# FILE01 — Data Integrity Audit

- Overall status: **FAIL**
- PASS: 21 | WARN: 13 | FAIL: 1 | SKIP: 0
- Read-only: no inputs were edited.
- Numbers are evidence of data consistency only; this is NOT proof of causal validity.

## Items requiring attention

- **[WARN] COLUMN_COUNT** — 72 columns; research outline lists 73 (revenue_diff_log_1 absent). Verify intended schema.
- **[WARN] INTERNAL_AGG_daily_net_revenue** — daily_net_revenue: 1 of 2002 dates differ from reaggregation of remaining transaction rows. Features may have been created before duplicate removal.
- **[WARN] INTERNAL_AGG_daily_total_amount** — daily_total_amount: 1 of 2002 dates differ from reaggregation of remaining transaction rows. Features may have been created before duplicate removal.
- **[WARN] INTERNAL_AGG_num_transactions_per_day** — num_transactions_per_day: 1 of 2002 dates differ from reaggregation of remaining transaction rows. Features may have been created before duplicate removal.
- **[WARN] INTERNAL_GRAPH_asset_account_flow** — asset_account_flow: 1 dates differ from accounting-code reaggregation. Account groups reproduce the existing notebook; taxonomy still needs business validation.
- **[WARN] FUTURE_7_HORIZON** — Last 7 observed dates with a non-null 7-day-ahead label: 7. Require seven future dates to avoid partial-horizon targets.
- **[WARN] OBSERVED_DAY_VS_CALENDAR_DAY** — Original lag_7, rolling_7 and future_7 features count observed transaction dates, NOT seven consecutive calendar days; no-transaction days are absent. Choose and document an observation-frequency policy before model training.
- **[WARN] MATCHED_RATIO_DEFINITION** — 1 distinct sales_matched_ratio values; daily ratios differ on 2002 dates. Original notebook calculates a GLOBAL ratio.
- **[WARN] REVENUE_PER_TRANSACTION_DEFINITION** — Original notebook uses row net_revenue / daily transaction count; this is not daily_net_revenue / daily transaction count. Review intended definition.
- **[WARN] LEAKAGE_RISK** — Day-ahead forecast must exclude same-day transaction aggregates, raw net_revenue, revenue_diff, and future_revenue_volatility_7 from inputs. See feature_timing_audit.csv.
- **[WARN] PUBLICATION_PRIVACY** — Potentially identifying fields present (5 columns). Company approval and disclosure-risk review required before public release.
- **[WARN] SOURCE_DATE_FORMAT** — Source contains 481 date cells stored as text and 0 unparseable dates. DD/MM/YYYY explicitly parsed as day-first; confirm against original ledger.
- **[WARN] SOURCE_ROW_RECONCILIATION** — Rows in source but not engineered: 45; in engineered but not source: 0. Missing rows may be due to deduplication or future-target filtering; check reasons.
- **[FAIL] SOURCE_DATE_BY_ENTRY_ID** — Different document_date for same entry_id: 681 / 8,540 records. Check Excel date formats and whether engineered file was built from exactly this source.

## Reproducibility

Input SHA-256 hashes are in `audit_summary.json`.
Outputs omit customer names, descriptions, invoice IDs and transaction amounts.
Do not publish this report or the underlying inputs until approved by the enterprise.
