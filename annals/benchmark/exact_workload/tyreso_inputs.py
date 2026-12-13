"""Normalize publicly released vouchers without retaining original identifiers."""
import argparse
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook


def source_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%d/%m/%Y","%d.%m.%Y"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    return None


def amount(value):
    try:
        result = Decimal(str(value).replace(",", ".").strip())
        return int((result * 100).to_integral_value()) if result.is_finite() else None
    except InvalidOperation:
        return None


def stable_token(*parts):
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def read_release(path):
    release = pd.Period(path.stem, freq="M")
    workbook = load_workbook(path, read_only=True, data_only=True)
    rows, stats = [], dict(release=str(release), rows=0, missing=0, payment_month_mismatch=0)
    try:
        content = workbook.active.values
        for header in content:
            columns = {str(x).strip().casefold(): i for i, x in enumerate(header) if x is not None}
            if {"fakturadatum", "bokföringsdatum", "betalningsdatum"} <= columns.keys():
                break
        else:
            raise ValueError(f"Missing required dates in {path}")
        allowed = {
            "issue": columns["fakturadatum"],
            "book": columns["bokföringsdatum"],
            "paid": columns["betalningsdatum"],
            "gross": next(i for k,i in columns.items() if k.startswith("fakturabelopp")),
            "vat": columns["momsbelopp"],
            "supplier": next(i for k,i in columns.items() if k in ("organisationsnr", "organisationsnummer", "orgnr")),
            "invoice": columns["fakturanummer"],
            "voucher": next(i for k,i in columns.items() if k in ("vernummer", "verifikationsnummer", "ver.nr")),
        }
        for raw in content:
            if not any(x is not None for x in raw):
                continue
            stats["rows"] += 1
            rec = {k: raw[i] for k,i in allowed.items()}
            issue, book, paid = (source_date(rec[k]) for k in ("issue","book","paid"))
            cents, vat = (amount(rec[k]) for k in ("gross","vat"))
            if None in (issue, book, paid, cents, rec["invoice"], rec["voucher"]):
                stats["missing"] += 1
                continue
            if (paid.year, paid.month) != (release.year, release.month):
                stats["payment_month_mismatch"] += 1
                continue
            inv = str(rec["invoice"]).strip()
            voucher = str(rec["voucher"]).strip()
            if not inv or not voucher:
                stats["missing"] += 1
                continue
            supplier = str(rec["supplier"]).strip() if rec["supplier"] is not None else ""
            group = stable_token("supplier", supplier) if supplier else ""
            invoice = stable_token("invoice", supplier, inv, issue.isoformat()) if supplier else ""
            key = stable_token("voucher", supplier, inv, issue.isoformat(), voucher)
            rows.append((key, invoice, group, issue, book, paid, cents, vat))
    finally:
        workbook.close()
    return rows, stats


def normalize(raw, manifest):
    collected, audit = [], []
    for month in manifest.month:
        rows, stats = read_release(raw / f"{month}.xlsx")
        collected.extend(rows)
        audit.append(stats)
    df = pd.DataFrame(collected, columns=["key", "invoice_group", "supplier", "issue", "book", "paid", "cents", "vat"])
    nonidentical = df.drop_duplicates().copy()
    repeats = nonidentical.key.duplicated(keep=False)
    complete = nonidentical.loc[~repeats].copy()
    for k in ("issue", "book", "paid"):
        complete[k] = pd.to_datetime(complete[k])
    delay = (complete.paid - complete.issue).dt.days
    earlier = delay < 0
    late = delay > 120
    eligible = complete.loc[~(earlier | late)].copy()
    eligible["multi_voucher"] = eligible.invoice_group.ne("") & eligible.invoice_group.duplicated(keep=False)
    eligible["payment_delay"] = (eligible.paid - eligible.issue).dt.days
    info = dict(raw_rows=sum(row["rows"] for row in audit),
                missing_rows=sum(row["missing"] for row in audit),
                wrong_release_month=sum(row["payment_month_mismatch"] for row in audit),
                exact_duplicate_rows=len(df)-len(nonidentical),
                conflicting_voucher_rows=int(repeats.sum()),
                negative_payment_delay=int(earlier.sum()),
                payment_delay_over_120=int(late.sum()), eligible_before_period_split=len(eligible))
    return eligible.sort_values(["issue", "key"]).reset_index(drop=True), pd.DataFrame(audit), info


def integer_month(series):
    return series.to_numpy(dtype="datetime64[M]").astype(np.int64)


def features(df):
    issue = df.issue
    cents = df.cents.to_numpy()
    vat = df.vat.to_numpy(dtype=float)
    share = np.divide(vat,np.maximum(1,np.abs(cents)))
    end = issue.dt.days_in_month.to_numpy() - issue.dt.day.to_numpy()
    md = issue.dt.month.to_numpy() * (2 * np.pi / 12)
    return np.column_stack([
        issue.dt.day, end, issue.dt.dayofweek, issue.dt.is_month_end, np.sin(md), np.cos(md),
        np.log1p(np.abs(cents)), np.sign(cents), np.log1p(np.abs(vat)), np.clip(share,-2,2),
    ]).astype(float)


def cohorts(df):
    tr = df.issue.between("2025-01-01", "2025-05-31")
    dv = df.issue.between("2025-06-01", "2025-08-31")
    te = df.issue.between("2026-01-01", "2026-06-30")
    assert not (tr & dv).any() and not (dv & te).any()
    for pick, start, cutoff in [(tr,"2025-01-01","2025-09-30"),(dv,"2025-06-01","2025-12-31"),
                                  (te,"2026-01-01","2026-10-31")]:
        assert len(df.loc[pick]) > 0 and df.loc[pick,"issue"].min() >= pd.Timestamp(start)
        assert df.loc[pick,"paid"].max() <= pd.Timestamp(cutoff)
        assert df.loc[pick,"issue"].max() + pd.Timedelta(days=120) <= pd.Timestamp(cutoff)
    return (df.loc[tr].copy(), df.loc[dv].copy(), df.loc[te].copy())


def main():
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args = p.parse_args()
    df, audit, summary = normalize(args.raw,pd.read_csv(args.raw/"manifest.csv"))
    a,b,c = cohorts(df)
    args.out.mkdir(parents=True,exist_ok=True)
    audit.to_csv(args.out/"file_audit.csv",index=False)
    summary["cohorts"] = {}
    known = set(pd.concat([a.supplier,b.supplier]).unique()) - {""}
    for kind, data in zip(("train","development","test"),(a,b,c)):
        x = features(data)
        invoice = integer_month(data.issue)
        actual = integer_month(data.book)
        dec = data.payment_delay.to_numpy()
        new = ~data.supplier.isin(known).to_numpy() & data.supplier.ne("").to_numpy()
        np.savez_compressed(args.out/f"{kind}_features.npz",
                            x=x, invoice=invoice, cents=data.cents.to_numpy(), unseen_vendor=new)
        np.savez_compressed(args.out/f"{kind}_outcomes.npz", posting=actual, delay=dec,
                            multi=data.multi_voucher.to_numpy())
        summary["cohorts"][kind] = dict(n=len(data), issuance_months=int(np.unique(invoice).size),
            invoice_posting_month_difference=int((invoice!=actual).sum()), missing_vat=int(np.isnan(x[:,8]).sum()),
            unseen_known_id_vendors_rows=int(new.sum()), multi_voucher_rows=int(data.multi_voucher.sum()),
            offset_outside_six_months=int((np.abs(actual-invoice)>6).sum()))
    (args.out/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v["n"] for k,v in summary["cohorts"].items()},flush=True)


if __name__=="__main__":
    main()
