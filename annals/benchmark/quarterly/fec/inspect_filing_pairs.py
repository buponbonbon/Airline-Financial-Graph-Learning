"""Verify linked versions of Schedule B disbursements in public FEC filings."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.request import Request, urlopen
import csv
import sqlite3


ROOT = Path(__file__).parent


def download(filing):
    out = ROOT / "filings" / f"{filing}.fec"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        request = Request(f"https://docquery.fec.gov/dcdev/posted/{filing}.fec",
                          headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=18) as response:
            body = response.read(90_000_001)
        if not body.lstrip(b"\xef\xbb\xbf").startswith(b"HDR") or len(body) > 90_000_000:
            raise ValueError("Missing, unrecognized or oversized filing")
        out.write_bytes(body)
    return out


def calendar(value):
    if len(value) != 8 or not value.isdigit():
        raise ValueError("Invalid YYYYMMDD date")
    return date(int(value[:4]), int(value[4:6]), int(value[6:8]))


def records(path):
    result = {}
    counts = Counter()
    with path.open("rb") as file:
        header = file.readline().rstrip(b"\r\n").split(b"\x1c")
        if header[0] != b"HDR" or header[1] != b"FEC" or header[2] not in {b"8.3", b"8.4", b"8.5", b"8.5.1"}:
            raise ValueError("Unsupported electronic filing layout")
        cover = file.readline().rstrip(b"\r\n").split(b"\x1c")
        if cover[0].startswith(b"F3X"):
            period = tuple(map(calendar, cover[13:15]))
        elif cover[0].startswith(b"F3"):
            period = tuple(map(calendar, cover[15:17]))
        else:
            raise ValueError("Unsupported report form")
        for raw in file:
            if not raw[:2].upper() == b"SB":
                continue
            row = raw.rstrip(b"\r\n").split(b"\x1c")
            if len(row) <= 20 or row[1] != cover[1] or not row[2]:
                continue
            tx = row[2]
            counts[tx] += 1
            if row[5] != b"ORG" or not row[6].strip():
                continue
            try:
                when = calendar(row[19])
                amount = Decimal(row[20].decode("ascii"))
            except (ValueError, InvalidOperation):
                continue
            if not amount.is_finite() or amount <= 0:
                continue
            payee = b" ".join(row[6].upper().split())
            result[tx] = (row[0].upper(), payee, when, amount)
    return header, cover, period, {tx: r for tx, r in result.items() if counts[tx] == 1}


def inspect(item):
    filing, eligible = item
    try:
        revised = records(download(filing))
        header, cover, period, updates = revised
        reference = header[5].removeprefix(b"FEC-")
        if not cover[0].endswith(b"A") or not reference.isdigit():
            raise ValueError("Amendment does not identify original filing")
        original = int(reference)
        old_header, old_cover, old_period, old_rows = records(download(original))
        if (old_header[5] or not old_cover[0].endswith(b"N") or
                old_cover[1] != cover[1] or old_period != period):
            raise ValueError("Original filing failed form, committee or coverage check")
    except (OSError, ValueError, IndexError) as exc:
        return (filing, "", 0, 0, 0, 0, 0, str(exc))
    prior = defaultdict(list)
    for tx, (_, payee, when, amount) in old_rows.items():
        prior[(payee, amount)].append((tx, when))
    compared = changed = out_of_list = same_payee_linked = day_changes = 0
    base = sqlite3.connect(ROOT / "fec-screen.sqlite")
    for tx, amt, mmdd in base.execute("""
        select tx, amount, date from disclosure where filing=? and version=x'41'
        group by tx having count(*)=1
    """, (filing,)):
        if tx not in old_rows or tx not in updates:
            continue
        line, p, day, value = old_rows[tx]
        new_line, new_p, corrected, revised_value = updates[tx]
        if ((p, line) != (new_p, new_line) or
                abs(revised_value - Decimal(amt.decode())) > Decimal("0.0001") or
                corrected.strftime("%m/%d/%Y").encode() != mmdd):
            continue
        same_payee_linked += 1
        if value != revised_value:
            continue
        compared += 1
        day_changes += int(day != corrected)
        if day.strftime("%Y-%m") == corrected.strftime("%Y-%m"):
            continue
        changed += 1
        candidates = {day.strftime("%Y-%m")}
        candidates.update(w.strftime("%Y-%m") for other, w in prior[(p, value)]
                          if other != tx and abs((w-day).days) <= 90)
        if corrected.strftime("%Y-%m") not in candidates:
            out_of_list += 1
    base.close()
    return (filing, original, compared, changed, out_of_list, day_changes, same_payee_linked, "")


def main():
    with sqlite3.connect(ROOT / "fec-screen.sqlite") as db:
        sample = db.execute("""
          with candidates as (
            select committee, filing, count(*) items
              from disclosure where version=x'41'
              group by committee, filing having items between 300 and 1000
          ) select max(filing), max(items) from candidates group by committee
            order by max(filing) desc limit 16
        """).fetchall()
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(inspect, sample))
    with (ROOT / "filing_pair_screen.csv").open("w", newline="") as out:
        reporter = csv.writer(out)
        reporter.writerow(["amended_filing", "original_filing", "matched_rows", "month_changed",
                           "outside_same_amount_list", "day_changed", "same_payee_with_amount_changes",
                           "exclusion"])
        reporter.writerows(records)
    for row in records:
        print(*row, sep="\t")
    print("Totals", "reports verified", sum(not row[-1] for row in records),
          "rows linked", sum(row[2] for row in records), "month changes", sum(row[3] for row in records),
          "out of list", sum(row[4] for row in records), "day changes", sum(row[5] for row in records),
          "linked including amount changes", sum(row[6] for row in records), flush=True)


if __name__ == "__main__":
    main()
