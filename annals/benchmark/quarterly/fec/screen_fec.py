"""Screen official FEC operating expenditures for observable report revisions."""

from collections import Counter
import sqlite3
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).parent
PERIODIC = {b"Q1", b"Q2", b"Q3", b"MY", b"YE", *(f"M{i}".encode() for i in range(1, 13))}


def rows(counter):
    with ZipFile(ROOT / "oppexp24.zip") as archive, archive.open("oppexp.txt") as data:
        for line in data:
            counter["bulk_rows"] += 1
            fields = line.rstrip(b"\r\n").split(b"|")
            if len(fields) != 26:
                counter["wrong_width"] += 1
                continue
            committee, version, year, rpt = fields[:4]
            file_number, transaction = fields[22:24]
            date, amount = fields[12:14]
            if (not file_number.isdigit() or not transaction or not date or not amount or
                    version not in (b"N", b"A") or rpt not in PERIODIC or fields[18] == b"X"):
                continue
            if len(date) != 10 or date[2:3] != b"/" or date[5:6] != b"/":
                counter["unexpected_date_format"] += 1
                continue
            month = date[-4:] + date[:2]
            counter["eligible"] += 1
            yield (committee, year+b"/"+rpt+b"/"+fields[6], transaction, version,
                   int(file_number), date, month, amount, fields[8].strip().upper(),
                   fields[4][:8])


def main():
    conn = sqlite3.connect(ROOT / "fec-screen.sqlite")
    conn.execute("pragma temp_store = file")
    conn.execute("pragma synchronous = off")
    conn.execute("drop table if exists disclosure")
    conn.execute("""create table disclosure
        (committee blob, report blob, tx blob, version blob, filing int, date blob,
         month blob, amount blob, payee blob, imageday blob)""")
    counter = Counter()
    conn.executemany("insert into disclosure values (?,?,?,?,?,?,?,?,?,?)", rows(counter))
    conn.commit()
    print(dict(counter), flush=True)
    print({v.decode(): n for v, n in conn.execute("select version, count(*) from disclosure group by version")}, flush=True)
    conn.execute("create index disclosure_key on disclosure(committee, report, tx, filing, version)")
    conn.execute("""create temp table matched as
    select committee, report, tx,
           min(case when version=x'4e' then filing end) as original,
           max(case when version=x'41' then filing end) as amendment,
           count(distinct case when version=x'4e' then filing end) as original_count,
           count(distinct case when version=x'41' then filing end) as amendment_count
      from disclosure
     group by committee, report, tx
    having original_count=1 and amendment_count>=1 and original<amendment
    """)
    matched = conn.execute("select count(*) from matched").fetchone()[0]
    print("Candidate original/amended keys", matched, flush=True)
    # Require identical reported payee and nominal amount. Check individual amended
    # report headers before treating any group as a verified amendment chain.
    screen = """select m.committee, m.report, m.tx, m.original, m.amendment,
                       n.date, a.date, n.month!=a.month as crosses,
                       n.imageday, a.imageday
                  from matched m
                  join disclosure n using (committee, report, tx)
                  join disclosure a using (committee, report, tx)
                 where n.filing=m.original and a.filing=m.amendment
                   and n.version=x'4e' and a.version=x'41'
                   and n.amount=a.amount and n.payee=a.payee and length(n.payee)>0"""
    for same, cnt in conn.execute("select crosses,count(*) from ("+screen+") group by crosses"):
        print("Same payee and amount", "crosses month" if same else "same month", cnt)
    for row in conn.execute("select * from ("+screen+") where crosses=1 limit 12"):
        print("Sample candidate chain", *[v.decode("latin-1") if isinstance(v, bytes) else v for v in row])


if __name__ == "__main__":
    main()
