#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FILE01 — AFGL Data Integrity Audit (READ ONLY).

Input chính: processed/engineered_data.xlsx
Input đối chiếu: raw/merged_dataset.xlsx
Output: results/file01_audit/

Không sửa/ghi đè file Excel, không huấn luyện mô hình.
Các báo cáo chỉ chứa chỉ số tổng hợp, tên cột, thống kê sai lệch;
KHÔNG xuất raw rows, customer_id, description, document_no, invoice_no.

Run from repository root:
    python scripts/file01_data_integrity_audit.py
or specify paths:
    python scripts/file01_data_integrity_audit.py --engineered processed/engineered_data.xlsx --merged raw/merged_dataset.xlsx

Exit code: 0 = no FAIL checks (WARN allowed); 2 = FAIL checks found;
           1 = input/runtime error (the summary may not be created).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "1.0.0"
NUM_ATOL = 1e-3
NUM_RTOL = 1e-9
CRITICAL_COLS = [
    "entry_id", "document_date", "debit_account", "credit_account", "amount",
    "net_revenue", "daily_net_revenue", "daily_total_amount",
]
ACCOUNT_GROUPS = {
    "revenue_account_flow": {511, 515, 711},
    "cost_account_flow": {632, 635, 641, 642, 811, 821},
    "asset_account_flow": {111, 112, 131, 133, 153, 242, 243},
    "liability_account_flow": {331, 333, 334, 338, 341},
}
# These calendar definitions, lag/rolling rules and group codes follow
# the uploaded Feature_Engineering.ipynb. They are *audited*, not endorsed.
LAG_BASES = {
    "revenue": "daily_net_revenue",
    "num_transactions": "num_transactions_per_day",
    "num_customers": "num_customers_per_day",
    "num_unique_debit_accounts": "num_unique_debit_accounts",
    "num_unique_credit_accounts": "num_unique_credit_accounts",
    "debit_credit_pair_count": "debit_credit_pair_count",
    "revenue_account_flow": "revenue_account_flow",
    "cost_account_flow": "cost_account_flow",
    "asset_account_flow": "asset_account_flow",
    "liability_account_flow": "liability_account_flow",
}
DIRECT_SAME_DAY = {
    "amount", "net_revenue", "daily_total_amount", "daily_net_revenue",
    "num_transactions_per_day", "num_customers_per_day", "revenue_diff",
    "revenue_per_transaction", "num_unmatched_transactions",
    "sales_matched", "sales_matched_ratio", "num_unique_debit_accounts",
    "num_unique_credit_accounts", "debit_credit_pair_count", "revenue_account_flow",
    "cost_account_flow", "asset_account_flow", "liability_account_flow",
    "debit_account", "credit_account", "description", "customer_id",
    "document_no", "invoice_no", "invoice_date", "entry_id",
}
CALENDAR_COLS = {
    "document_date", "year", "month", "quarter", "day_of_week",
    "is_weekend", "is_month_start", "is_month_end", "is_quarter_end",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "is_covid_period", "is_post_covid_period",
}
FUTURE_TARGETS = {"future_revenue_volatility_7"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fin:
        for chunk in iter(lambda: fin.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_native(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime, date)):
        return x.isoformat()
    if isinstance(x, dict):
        return {str(k): as_native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [as_native(v) for v in x]
    return x


def parse_date_one(v):
    if v is None or pd.isna(v):
        return pd.NaT
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(v).normalize()
    if isinstance(v, (int, float)) and 20000 <= v <= 80000:
        # Excel serial date is possible, but do not apply to arbitrary numbers.
        return (pd.Timestamp("1899-12-30") + pd.Timedelta(days=float(v))).normalize()
    s = str(v).strip()
    if not s:
        return pd.NaT
    # Source 2018 contains DD/MM/YYYY as well as real Excel date cells.
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}(?:\s+.*)?", s):
        return pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return pd.to_datetime(s, errors="coerce")
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def parse_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.map(parse_date_one), errors="coerce").dt.normalize()


def numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def equal_num(a: pd.Series, b: pd.Series) -> pd.Series:
    aa, bb = numeric(a).align(numeric(b), join="outer")
    match = np.isclose(aa.to_numpy(dtype=float), bb.to_numpy(dtype=float),
                       atol=NUM_ATOL, rtol=NUM_RTOL, equal_nan=True)
    return pd.Series(match, index=aa.index)


def clean_code(s: pd.Series) -> pd.Series:
    def norm(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (int, float)) and float(v).is_integer():
            return str(int(v))
        txt = str(v).strip()
        return txt[:-2] if re.fullmatch(r"\d+\.0", txt) else txt
    return s.map(norm)


class Report:
    def __init__(self, outdir: Path):
        self.outdir = outdir
        self.checks: list[dict] = []
        self.stats: dict = {}
        self.features: list[dict] = []
        self.fileinfo: dict = {}

    def check(self, ident: str, status: str, category: str, message: str,
              count: int | None = None):
        assert status in {"PASS", "WARN", "FAIL", "INFO", "SKIP"}
        item = {"id": ident, "status": status, "category": category,
                "count": count, "message": message}
        self.checks.append(item)
        print(f"[{status:4}] {ident}: {message}", flush=True)

    def metric(self, name: str, value):
        self.stats[name] = as_native(value)

    def feature(self, name: str, category: str, compared: int, mismatches: int,
                interpretation: str):
        if compared == 0:
            status = "SKIP"
        else:
            status = "PASS" if mismatches == 0 else "FAIL"
        self.features.append({
            "feature": name, "status": status, "compared_days": compared,
            "mismatch_days": mismatches,
            "rule": interpretation,
        })

    def save(self):
        self.outdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.checks).to_csv(self.outdir / "audit_checks.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(self.features).to_csv(self.outdir / "feature_consistency.csv", index=False, encoding="utf-8-sig")
        counts = {k: sum(row["status"] == k for row in self.checks) for k in ["PASS", "WARN", "FAIL", "INFO", "SKIP"]}
        summary = {
            "audit_version": VERSION,
            "created_local": datetime.now().astimezone().isoformat(),
            "status": "FAIL" if counts["FAIL"] else "WARN" if counts["WARN"] else "PASS",
            "check_counts": counts,
            "stats": self.stats,
            "input_manifest": self.fileinfo,
            "runtime": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
            },
            "checks": self.checks,
        }
        (self.outdir / "audit_summary.json").write_text(
            json.dumps(as_native(summary), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8")
        lines = [
            "# FILE01 — Data Integrity Audit", "",
            f"- Overall status: **{summary['status']}**",
            f"- PASS: {counts['PASS']} | WARN: {counts['WARN']} | FAIL: {counts['FAIL']} | SKIP: {counts['SKIP']}",
            "- Read-only: no inputs were edited.",
            "- Numbers are evidence of data consistency only; this is NOT proof of causal validity.",
            "", "## Items requiring attention", "",
        ]
        critical = [row for row in self.checks if row["status"] in {"FAIL", "WARN"}]
        for row in critical:
            lines.append(f"- **[{row['status']}] {row['id']}** — {row['message']}")
        if not critical:
            lines.append("- No critical or warning checks.")
        lines += ["", "## Reproducibility", "", "Input SHA-256 hashes are in `audit_summary.json`.",
                  "Outputs omit customer names, descriptions, invoice IDs and transaction amounts.",
                  "Do not publish this report or the underlying inputs until approved by the enterprise."]
        (self.outdir / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n" + "=" * 78)
        print(f"FILE01 COMPLETED | STATUS={summary['status']} | PASS={counts['PASS']} WARN={counts['WARN']} FAIL={counts['FAIL']}")
        print(f"OUTPUT: {self.outdir.resolve()}")
        return summary


def resolve_input(repo: Path, provided: str | None, relative_candidates: list[str]) -> Path:
    if provided:
        path = Path(provided).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()
    for rel in relative_candidates:
        candidate = repo / rel
        if candidate.is_file():
            return candidate
    return repo / relative_candidates[0]


def one_per_day(df: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    fields = [c for c in fields if c in df.columns]
    # Column first is exactly how original notebook joined daily features.
    return df.loc[df["_date"].notna()].groupby("_date", sort=True)[fields].first()


def check_daily_feature(rep: Report, daily: pd.DataFrame, expected: pd.Series,
                        feature: str, explanation: str,
                        ignore_first: int = 0, ignore_last: int = 0):
    if feature not in daily.columns:
        rep.feature(feature, "temporal", 0, 0, "MISSING COLUMN; " + explanation)
        rep.check("FEATURE_MISSING_" + feature, "WARN", "feature", f"Missing column {feature}")
        return
    observed = daily[feature]
    expected = expected.reindex(daily.index)
    if ignore_first:
        observed = observed.iloc[ignore_first:]
        expected = expected.iloc[ignore_first:]
    if ignore_last:
        observed = observed.iloc[:-ignore_last]
        expected = expected.iloc[:-ignore_last]
    cmp = equal_num(observed, expected)
    mismatch = int((~cmp).sum())
    rep.feature(feature, "temporal", len(cmp), mismatch, explanation)


def audit(repo: Path, engineered: Path, merged: Path | None, outdir: Path) -> int:
    rep = Report(outdir)
    print("=" * 78)
    print("FILE01 — AFGL DATA INTEGRITY AUDIT | v" + VERSION)
    print("READ ONLY | No training | No raw records in output")
    print("=" * 78, flush=True)
    if not engineered.is_file():
        print("[ERROR] Engineered input file not found: " + str(engineered))
        return 1

    rep.fileinfo["engineered"] = {
        "filename": engineered.name, "bytes": engineered.stat().st_size,
        "sha256": sha256_file(engineered),
    }
    print(f"[LOAD] engineered_data.xlsx ({engineered.stat().st_size:,} bytes)")
    df = pd.read_excel(engineered, engine="openpyxl")
    df.columns = df.columns.map(str).str.strip()
    n, m = df.shape
    rep.metric("engineered_rows", n)
    rep.metric("engineered_columns", m)
    rep.check("SHAPE", "INFO", "schema", f"Engineered dataset has {n:,} rows and {m} columns.")
    if m == 72:
        rep.check("COLUMN_COUNT", "WARN", "schema", "72 columns; research outline lists 73 (revenue_diff_log_1 absent). Verify intended schema.")
    else:
        rep.check("COLUMN_COUNT", "INFO", "schema", f"Observed {m} columns; compare to research outline schema manually.")

    dup_col = int(df.columns.duplicated().sum())
    rep.check("DUPLICATED_COLUMN_NAMES", "FAIL" if dup_col else "PASS", "schema", f"Duplicated column names: {dup_col}", dup_col)
    missing_cols = [x for x in CRITICAL_COLS if x not in df.columns]
    rep.check("CRITICAL_COLUMNS", "FAIL" if missing_cols else "PASS", "schema",
              "Missing critical: " + ", ".join(missing_cols) if missing_cols else "All required core columns present.", len(missing_cols))
    if missing_cols:
        rep.save()
        return 2

    # All date parsing is done on in-memory copies.
    raw_date_type_summary = df["document_date"].map(lambda v: type(v).__name__).value_counts()
    rep.metric("engineered_date_cell_types", raw_date_type_summary.to_dict())
    df["_date"] = parse_dates(df["document_date"])
    invalid_date = int(df["_date"].isna().sum())
    rep.check("ENGINEERED_DATE_PARSE", "FAIL" if invalid_date else "PASS", "temporal",
              f"Unparseable document_date rows: {invalid_date}", invalid_date)
    dated = df[df["_date"].notna()]
    dates = pd.DatetimeIndex(sorted(dated["_date"].unique()))
    rep.metric("distinct_transaction_dates", len(dates))
    if len(dates):
        rep.metric("min_date", dates.min())
        rep.metric("max_date", dates.max())
        rep.metric("observed_gap_days_gt_1", int((pd.Series(dates).diff().dt.days.dropna() > 1).sum()))
        rep.metric("calendar_days_in_span", int((dates[-1] - dates[0]).days + 1))
    rep.check("TIME_COVERAGE", "INFO", "temporal",
              f"Observed {len(dates):,} distinct days; range {dates.min().date() if len(dates) else 'NA'} to {dates.max().date() if len(dates) else 'NA'}. Day gaps are not automatically errors.")
    yearly = dated.groupby(dated["_date"].dt.year).agg(
        transaction_rows=("entry_id", "size"), observed_days=("_date", "nunique"))
    yearly.index.name = "year"
    yearly.reset_index().to_csv(outdir / "yearly_coverage.csv", index=False, encoding="utf-8-sig")

    # Missing and infinite observations, without exposing any cell value.
    missing_rows = []
    for col in [c for c in df.columns if c != "_date"]:
        na = int(df[col].isna().sum())
        inf = 0
        if pd.api.types.is_numeric_dtype(df[col]):
            inf = int(np.isinf(numeric(df[col]).to_numpy(dtype=float)).sum())
        missing_rows.append({"column": col, "missing_count": na,
                             "missing_percent": round(na / max(1, n) * 100, 3),
                             "infinite_count": inf})
    pd.DataFrame(missing_rows).sort_values("missing_count", ascending=False).to_csv(
        outdir / "missing_values.csv", index=False, encoding="utf-8-sig")
    bad_numeric = [col for col in ["amount", "net_revenue", "daily_net_revenue", "daily_total_amount"]
                   if (numeric(df[col]).isna() & df[col].notna()).any()]
    rep.check("FINANCIAL_NUMERIC_TYPES", "FAIL" if bad_numeric else "PASS", "financial",
              "Unparseable numeric columns: " + ", ".join(bad_numeric) if bad_numeric else "Core financial amounts are numeric.")
    missing_amt = int(numeric(df["amount"]).isna().sum())
    missing_tgt = int(numeric(df["daily_net_revenue"]).isna().sum())
    rep.check("CORE_VALUES_PRESENT", "FAIL" if (missing_amt or missing_tgt) else "PASS", "financial",
              f"Missing amount rows: {missing_amt}; missing daily_net_revenue rows: {missing_tgt}")

    exact_dups = int(df.drop(columns=["_date"]).duplicated().sum())
    business_keys = [x for x in ["document_date", "document_no", "description", "debit_account", "credit_account", "amount"] if x in df]
    business_dups = int(df.duplicated(subset=business_keys).sum())
    rep.metric("exact_duplicate_rows", exact_dups)
    rep.metric("business_key_duplicate_rows", business_dups)
    rep.check("DUPLICATE_RECORDS", "WARN" if (exact_dups or business_dups) else "PASS", "data_quality",
              f"Exact duplicate rows: {exact_dups}; transaction-key duplicate rows: {business_dups}. Review rather than delete automatically.")
    entry_dups = int(df["entry_id"].duplicated().sum())
    rep.check("ENTRY_ID_UNIQUE", "FAIL" if entry_dups else "PASS", "data_quality",
              f"Duplicate entry_id: {entry_dups}", entry_dups)

    debit = clean_code(df["debit_account"])
    credit = clean_code(df["credit_account"])
    invalid_acct = int(((debit == "") | (credit == "")).sum())
    acct_nodes = set(debit[debit != ""]) | set(credit[credit != ""])
    pair_mask = (debit != "") & (credit != "")
    pair_count = len(set(zip(debit[pair_mask], credit[pair_mask])))
    rep.metric("account_nodes", len(acct_nodes))
    rep.metric("observed_directed_pairs", pair_count)
    graph_frame = pd.DataFrame({"_date": df["_date"], "pair": debit + "->" + credit})
    daily_edge_counts = graph_frame.loc[graph_frame["_date"].notna()].groupby("_date")["pair"].nunique()
    rep.metric("median_unique_directed_pairs_per_observed_day", float(daily_edge_counts.median()) if len(daily_edge_counts) else 0)
    rep.metric("observed_days_with_fewer_than_three_pairs", int((daily_edge_counts < 3).sum()))
    rep.check("ACCOUNT_GRAPH", "FAIL" if invalid_acct else "PASS", "graph",
              f"{len(acct_nodes)} account codes; {pair_count} directed debit-credit pairs; {invalid_acct} rows missing account.")
    active_by_day = dated.groupby("_date").size()
    rep.metric("one_transaction_days", int((active_by_day == 1).sum()))
    rep.metric("max_transactions_in_a_day", int(active_by_day.max()) if len(active_by_day) else 0)
    rep.metric("average_transactions_per_observed_day", round(float(active_by_day.mean()), 3) if len(active_by_day) else 0)
    rep.check("GRAPH_SPARSITY", "INFO", "graph",
              f"Single-transaction dates: {int((active_by_day == 1).sum())}. Graph nodes/edges aggregated across 8 years do NOT guarantee enough daily edges.")

    # Date-based target must be constant across all transactions on the same date.
    series_cols = [
        "daily_net_revenue", "daily_total_amount", "num_transactions_per_day",
        "num_customers_per_day", "num_unique_debit_accounts", "num_unique_credit_accounts",
        "debit_credit_pair_count", "revenue_account_flow", "cost_account_flow",
        "asset_account_flow", "liability_account_flow", "sales_matched_ratio",
        "future_revenue_volatility_7", "revenue_per_transaction",
    ] + [c for c in df if "_lag_" in c or "rolling_7" in c or "volatility_7" in c]
    # revenue_per_transaction is per transaction in the historical code; DO NOT test as daily constant.
    series_cols = [c for c in dict.fromkeys(series_cols) if c in df and c != "revenue_per_transaction"]
    cardinality = dated.groupby("_date")[series_cols].nunique(dropna=False)
    daily_variable_mismatches = {str(k): int((cardinality[k] > 1).sum()) for k in cardinality.columns}
    daily_problem_columns = [k for k, v in daily_variable_mismatches.items() if v]
    rep.metric("daily_nonconstant_feature_days", {k: v for k, v in daily_variable_mismatches.items() if v})
    rep.check("DAY_LEVEL_FEATURE_CONSISTENCY", "FAIL" if daily_problem_columns else "PASS", "feature",
              "Daily values inconsistent within a date for: " + ", ".join(daily_problem_columns)
              if daily_problem_columns else f"All {len(series_cols)} expected day-level columns are constant within each observed date.")

    daily = one_per_day(df, list(dict.fromkeys(series_cols + ["year", "month", "quarter", "day_of_week", "is_weekend",
                                                "is_month_start", "is_month_end", "is_quarter_end", "month_sin", "month_cos",
                                                "dow_sin", "dow_cos", "is_covid_period", "is_post_covid_period",
                                                "revenue_diff"])))
    for k in ["daily_net_revenue", "daily_total_amount", "num_transactions_per_day"]:
        daily[k] = numeric(daily[k])

    # Recompute daily aggregates from current, deduplicated engineered transactions.
    if len(daily):
        aggs = dated.groupby("_date").agg(
            _target_sum=("net_revenue", lambda x: numeric(x).sum()),
            _amount_sum=("amount", lambda x: numeric(x).sum()),
            _row_count=("entry_id", "size"),
            _customers=("customer_id", "nunique"),
        )
        cross = [
            ("daily_net_revenue", "_target_sum"),
            ("daily_total_amount", "_amount_sum"),
            ("num_transactions_per_day", "_row_count"),
            ("num_customers_per_day", "_customers"),
        ]
        for col, reference in cross:
            if col in daily.columns:
                mism = int((~equal_num(daily[col], aggs[reference])).sum())
                rep.check("INTERNAL_AGG_" + col, "WARN" if mism else "PASS", "financial",
                          f"{col}: {mism} of {len(daily)} dates differ from reaggregation of remaining transaction rows. "
                          "Features may have been created before duplicate removal.", mism)

        # Reconstruct source-of-graph aggregates from remaining transaction rows.
        # These differ from prior code only if dates/transaction duplicates are inconsistent.
        acct_diag = dated[["_date", "debit_account", "credit_account", "amount"]].copy()
        acct_diag["_debit"] = clean_code(acct_diag["debit_account"])
        acct_diag["_credit"] = clean_code(acct_diag["credit_account"])
        acct_diag["_amount"] = numeric(acct_diag["amount"]).fillna(0)
        for field, account_group in ACCOUNT_GROUPS.items():
            if field in daily:
                labels = set(str(code) for code in account_group)
                active = acct_diag["_debit"].isin(labels) | acct_diag["_credit"].isin(labels)
                expect = acct_diag["_amount"].where(active, 0).groupby(acct_diag["_date"]).sum().reindex(daily.index)
                mismatch = int((~equal_num(daily[field], expect)).sum())
                rep.check("INTERNAL_GRAPH_" + field, "WARN" if mismatch else "PASS", "graph",
                          f"{field}: {mismatch} dates differ from accounting-code reaggregation. "
                          "Account groups reproduce the existing notebook; taxonomy still needs business validation.")
        for field, col in [("num_unique_debit_accounts", "_debit"),
                           ("num_unique_credit_accounts", "_credit")]:
            if field in daily:
                expect = acct_diag.groupby("_date")[col].nunique().reindex(daily.index)
                mismatch = int((~equal_num(daily[field], expect)).sum())
                rep.check("INTERNAL_GRAPH_" + field, "WARN" if mismatch else "PASS", "graph",
                          f"{field}: {mismatch} date-level differences after deduplication.")
        if "debit_credit_pair_count" in daily:
            pairs = (acct_diag["_debit"] + "_" + acct_diag["_credit"]).groupby(acct_diag["_date"]).nunique().reindex(daily.index)
            mismatch = int((~equal_num(daily["debit_credit_pair_count"], pairs)).sum())
            rep.check("INTERNAL_GRAPH_debit_credit_pair_count", "WARN" if mismatch else "PASS", "graph",
                      f"Distinct debit-credit pairs differ on {mismatch} dates after deduplication.")

        for label, source in LAG_BASES.items():
            if source not in daily:
                continue
            vals = numeric(daily[source])
            for lag in (1, 7):
                key = f"{label}_lag_{lag}"
                if key in daily:
                    check_daily_feature(rep, daily, vals.shift(lag).fillna(0), key,
                                        f"shift({lag}) over observed transaction dates; missing filled with zero")
        for f, src in [("revenue_rolling_7", "daily_net_revenue"), ("amount_rolling_7", "daily_total_amount")]:
            check_daily_feature(rep, daily,
                                numeric(daily[src]).shift(1).rolling(7, min_periods=2).mean().fillna(0),
                                f, "Previous 7 observed dates, excluding current date; min_periods=2")
        for f, src in [("revenue_volatility_7", "daily_net_revenue"), ("amount_volatility_7", "daily_total_amount")]:
            check_daily_feature(rep, daily,
                                numeric(daily[src]).shift(1).rolling(7, min_periods=2).std().fillna(0),
                                f, "Past 7 observed dates, sample std (ddof=1), excluding current date")
        if "revenue_diff" in daily:
            check_daily_feature(rep, daily, numeric(daily["daily_net_revenue"]).diff(),
                                "revenue_diff", "Current-day target minus previous observed-day target: LEAKAGE for day-ahead forecast")
        if "future_revenue_volatility_7" in daily:
            vals = numeric(daily["daily_net_revenue"]).to_numpy(dtype=float)
            expected = np.array([np.std(vals[i+1:i+8], ddof=1) if len(vals[i+1:i+8]) >= 2 else np.nan
                                 for i in range(len(vals))])
            check_daily_feature(rep, daily,
                                pd.Series(expected, index=daily.index),
                                "future_revenue_volatility_7",
                                "Target only: sample std over next up-to-7 OBSERVED days; last 7 dates excluded from reproducibility check",
                                ignore_last=7)
            # For full 7 future values the final 7 dates cannot carry complete labels.
            future_short = min(7, len(daily))
            valid_tail = int(daily["future_revenue_volatility_7"].iloc[-future_short:].notna().sum())
            rep.check("FUTURE_7_HORIZON", "WARN" if valid_tail else "PASS", "leakage",
                      f"Last {future_short} observed dates with a non-null 7-day-ahead label: {valid_tail}. "
                      "Require seven future dates to avoid partial-horizon targets.")

        for f in [c for c in daily if c.endswith("_log")]:
            src = f[:-4]
            if src in daily:
                original = numeric(daily[src])
                invalid_log = int((original < -1).sum())
                if invalid_log:
                    rep.check("LOG_DOMAIN_" + src, "WARN", "feature",
                              f"{src} has {invalid_log} days below -1; log1p is undefined on those values.")
                with np.errstate(divide="ignore", invalid="ignore"):
                    expected = np.log1p(original)
                warmup = 7 if "lag_7" in f else 1 if "lag_1" in f else 2 if "rolling_7" in f else 0
                check_daily_feature(rep, daily, pd.Series(expected, index=daily.index),
                                    f, "log1p(source); initial pre-fill NaN period excluded",
                                    ignore_first=warmup)
        # Calendar transformations: useful for silent date-misparse detection.
        dates_series = pd.Series(daily.index, index=daily.index)
        cal = {
            "year": dates_series.dt.year, "month": dates_series.dt.month,
            "quarter": dates_series.dt.quarter,
            "day_of_week": dates_series.dt.dayofweek + 1,
            "is_weekend": dates_series.dt.dayofweek.isin([5, 6]).astype(int),
            "is_month_start": dates_series.dt.is_month_start.astype(int),
            "is_month_end": dates_series.dt.is_month_end.astype(int),
            "is_quarter_end": dates_series.dt.is_quarter_end.astype(int),
            "month_sin": np.sin(2*np.pi*dates_series.dt.month/12),
            "month_cos": np.cos(2*np.pi*dates_series.dt.month/12),
            "dow_sin": np.sin(2*np.pi*dates_series.dt.dayofweek/7),
            "dow_cos": np.cos(2*np.pi*dates_series.dt.dayofweek/7),
            "is_covid_period": ((dates_series >= pd.Timestamp("2020-01-23")) &
                                (dates_series <= pd.Timestamp("2022-12-31"))).astype(int),
            "is_post_covid_period": (dates_series > pd.Timestamp("2022-12-31")).astype(int),
        }
        for f, expected in cal.items():
            if f in daily:
                check_daily_feature(rep, daily, pd.Series(expected, index=daily.index),
                                    f, "Calendar rule used in Feature_Engineering.ipynb")

    n_feat_failed = sum(f["status"] == "FAIL" for f in rep.features)
    rep.check("FEATURE_RECALC_SUMMARY", "FAIL" if n_feat_failed else "PASS", "feature",
              f"{len(rep.features)} feature rules audited; {n_feat_failed} features differ from reconstructed definitions. "
              "Detailed counts in feature_consistency.csv")

    rep.check("OBSERVED_DAY_VS_CALENDAR_DAY", "WARN", "temporal",
              "Original lag_7, rolling_7 and future_7 features count observed transaction dates, "
              "NOT seven consecutive calendar days; no-transaction days are absent. "
              "Choose and document an observation-frequency policy before model training.")
    # Existing notebook used global ratio and row-level revenue/num_transactions,
    # which differ from definitions implied by their descriptions.
    if "sales_matched_ratio" in df and "sales_matched" in df:
        sratio = numeric(df["sales_matched_ratio"])
        num_distinct = int(sratio.nunique(dropna=True))
        daily_match = dated.groupby("_date")["sales_matched"].apply(lambda x: x.astype(str).str.lower().isin(["true", "1"]).mean())
        if len(daily):
            ratio_mismatch = int((~equal_num(daily["sales_matched_ratio"], daily_match)).sum())
        else:
            ratio_mismatch = 0
        rep.check("MATCHED_RATIO_DEFINITION", "WARN" if ratio_mismatch else "PASS", "feature",
                  f"{num_distinct} distinct sales_matched_ratio values; daily ratios differ on {ratio_mismatch} dates. "
                  "Original notebook calculates a GLOBAL ratio.")
    if "revenue_per_transaction" in df:
        rep.check("REVENUE_PER_TRANSACTION_DEFINITION", "WARN", "feature",
                  "Original notebook uses row net_revenue / daily transaction count; "
                  "this is not daily_net_revenue / daily transaction count. Review intended definition.")

    # Temporal leakage risk inventory (not a claim every contemporaneous column is intrinsically invalid).
    inventory = []
    for col in [c for c in df.columns if c != "_date"]:
        if col in FUTURE_TARGETS:
            tag, decision = "FUTURE_TARGET", "TARGET_ONLY"
        elif col in DIRECT_SAME_DAY:
            tag, decision = "CURRENT_DAY_OR_IDENTIFIER", "EXCLUDE_FROM_DAY_AHEAD_FEATURES"
        elif col in CALENDAR_COLS:
            tag, decision = "KNOWN_CALENDAR", "ALLOWED_IF_KNOWN_AT_FORECAST_ORIGIN"
        elif any(k in col for k in ["_lag_", "_rolling_7", "revenue_volatility_7", "amount_volatility_7"]):
            tag, decision = "HISTORICAL_DERIVED", "ALLOW_ONLY_AFTER_RECALC_AND_TIMING_CHECK"
        else:
            tag, decision = "OTHER_OR_UNKNOWN", "MANUAL_REVIEW"
        if col == "daily_net_revenue":
            decision = "PRIMARY_TARGET_ONLY"
        if col in {"document_date"}:
            decision = "TIME_INDEX_ONLY"
        inventory.append({"column": col, "timing_class": tag, "day_ahead_recommendation": decision})
    pd.DataFrame(inventory).to_csv(outdir / "feature_timing_audit.csv", index=False, encoding="utf-8-sig")
    rep.check("LEAKAGE_RISK", "WARN", "leakage",
              "Day-ahead forecast must exclude same-day transaction aggregates, raw net_revenue, revenue_diff, "
              "and future_revenue_volatility_7 from inputs. See feature_timing_audit.csv.")
    privcols = [x for x in ["customer_id", "description", "document_no", "invoice_no", "invoice_date"] if x in df]
    rep.check("PUBLICATION_PRIVACY", "WARN" if privcols else "PASS", "privacy",
              f"Potentially identifying fields present ({len(privcols)} columns). "
              "Company approval and disclosure-risk review required before public release.")

    # Independent source reconciliation via unique entry_id, never by row order.
    if merged is None or not merged.is_file():
        rep.check("MERGED_REFERENCE", "SKIP", "reconciliation",
                  "merged_dataset.xlsx unavailable; source-level date and amount consistency NOT checked.")
    else:
        rep.fileinfo["merged"] = {"filename": merged.name, "bytes": merged.stat().st_size,
                                  "sha256": sha256_file(merged)}
        print(f"[LOAD] merged_dataset.xlsx ({merged.stat().st_size:,} bytes)")
        src = pd.read_excel(merged, engine="openpyxl")
        src.columns = src.columns.map(str).str.strip()
        rep.metric("merged_rows", len(src))
        rep.metric("merged_columns", len(src.columns))
        if not {"entry_id", "document_date"}.issubset(src.columns):
            rep.check("SOURCE_KEY", "FAIL", "reconciliation", "Missing entry_id/document_date from merged source.")
        else:
            src_dates = src["document_date"]
            src_string_date = int(src_dates.map(lambda v: isinstance(v, str)).sum())
            src["_date"] = parse_dates(src_dates)
            bad_src_date = int(src["_date"].isna().sum())
            rep.check("SOURCE_DATE_FORMAT", "WARN" if src_string_date or bad_src_date else "PASS", "reconciliation",
                      f"Source contains {src_string_date} date cells stored as text and {bad_src_date} unparseable dates. "
                      "DD/MM/YYYY explicitly parsed as day-first; confirm against original ledger.")
            src_idx = src.set_index("entry_id", drop=False)
            eng_idx = df.set_index("entry_id", drop=False)
            if src_idx.index.has_duplicates or eng_idx.index.has_duplicates:
                rep.check("SOURCE_JOIN", "FAIL", "reconciliation", "entry_id not unique; source comparison aborted.")
            else:
                only_src = src_idx.index.difference(eng_idx.index)
                only_eng = eng_idx.index.difference(src_idx.index)
                common = src_idx.index.intersection(eng_idx.index)
                rep.metric("source_rows_missing_from_engineered", len(only_src))
                rep.metric("engineered_rows_absent_from_source", len(only_eng))
                rep.metric("matched_entry_id_count", len(common))
                rep.check("SOURCE_ROW_RECONCILIATION", "WARN" if len(only_src) or len(only_eng) else "PASS", "reconciliation",
                          f"Rows in source but not engineered: {len(only_src)}; in engineered but not source: {len(only_eng)}. "
                          "Missing rows may be due to deduplication or future-target filtering; check reasons.")
                if len(common):
                    a = eng_idx.loc[common].sort_index()
                    b = src_idx.loc[common].sort_index()
                    neqdate = (a["_date"].to_numpy() != b["_date"].to_numpy())
                    # pd.NaT compare unequal: treat as discrepancy too.
                    date_count = int(neqdate.sum())
                    rep.metric("entry_id_document_date_mismatch", date_count)
                    year_count = int((a["_date"].dt.year.to_numpy() != b["_date"].dt.year.to_numpy()).sum())
                    rep.metric("entry_id_document_year_mismatch", year_count)
                    rep.check("SOURCE_DATE_BY_ENTRY_ID", "FAIL" if date_count else "PASS", "reconciliation",
                              f"Different document_date for same entry_id: {date_count:,} / {len(common):,} records. "
                              "Check Excel date formats and whether engineered file was built from exactly this source.")
                    for col in ["amount", "net_revenue"]:
                        if col in a and col in b:
                            diffs = int((~equal_num(a[col], b[col])).sum())
                            rep.check("SOURCE_" + col.upper(), "FAIL" if diffs else "PASS", "reconciliation",
                                      f"{col} differs for {diffs:,} matched transaction IDs.")
                    for col in ["debit_account", "credit_account"]:
                        if col in a and col in b:
                            diffs = int((clean_code(a[col]) != clean_code(b[col])).sum())
                            rep.check("SOURCE_" + col.upper(), "FAIL" if diffs else "PASS", "reconciliation",
                                      f"{col} differs for {diffs:,} matched transaction IDs.")

    # At the forecast granularity there are N distinct days, NOT N transaction rows.
    rep.check("EFFECTIVE_DAILY_SAMPLE", "INFO", "modeling",
              f"{n:,} transactions represent {len(dates):,} day-level samples for daily forecasting. "
              "Train/validation/test split MUST use unique dates; no day may cross boundaries.")
    # Audit outputs are aggregate-only. No per-date revenue/amount/customer details are exported.
    summary = rep.save()
    return 2 if summary["status"] == "FAIL" else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AFGL FILE01 read-only audit")
    parser.add_argument("--engineered", default=None, help="Excel feature dataset; default processed/engineered_data.xlsx")
    parser.add_argument("--merged", default=None, help="Excel source comparison; default raw/merged_dataset.xlsx")
    parser.add_argument("--no-merged", action="store_true", help="Skip merged source reconciliation")
    parser.add_argument("--output", default=None, help="Output directory; default results/file01_audit")
    args = parser.parse_args()
    # Script is expected to be in <repo>/scripts/ even if called from another cwd.
    repo = Path(__file__).resolve().parent.parent
    engineered = resolve_input(repo, args.engineered, ["processed/engineered_data.xlsx", "data/processed/engineered_data.xlsx", "engineered_data.xlsx"])
    merged = None if args.no_merged else resolve_input(repo, args.merged, ["raw/merged_dataset.xlsx", "data/raw/merged_dataset.xlsx", "merged_dataset.xlsx"])
    outdir = (Path(args.output).expanduser().resolve() if args.output else repo / "results" / "file01_audit")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[ENV] Python {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__}")
    try:
        return audit(repo, engineered, merged, outdir)
    except Exception as exc:
        print(f"[ERROR] FILE01 stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("[HINT] Inputs were not modified. Correct the error and rerun.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
