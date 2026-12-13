"""Verify additional public Schedule B filing pairs without exporting line details."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
PAST=HERE/'fec'
sys.path.insert(0,str(PAST))
import inspect_filing_pairs as prior


def main():
    base=PAST/'fec-screen.sqlite'
    root=HERE/'fec-work'
    root.mkdir(exist_ok=True)
    if not (root/base.name).exists():
        (root/base.name).symlink_to(base)
    prior.ROOT=root
    with sqlite3.connect(f'file:{base}?mode=ro',uri=True) as db:
        old=set()
        with (PAST/'filing_pair_screen.csv').open(newline='') as source:
            old.update(int(row['amended_filing']) for row in csv.DictReader(source))
        raw=db.execute("""select committee, filing, count(*) items
              from disclosure where version=x'41'
              group by committee, filing having items between 150 and 699
              order by filing asc""").fetchall()
    used=set()
    tasks=[]
    for lo,hi in ((150,349),(350,699)):
        sample=[]
        for committee,filing,n in raw:
            if lo<=n<=hi and filing not in old and committee not in used:
                sample.append((filing,n))
                used.add(committee)
                if len(sample)==32:
                    break
        tasks.extend(sample)
    print(f'Selected {len(tasks)} filing pairs.',flush=True)
    fields=['amended_filing','original_filing','matched_rows','month_changed',
             'outside_same_amount_list','day_changed','same_payee_with_amount_changes','exclusion']
    with ThreadPoolExecutor(3) as pool, (HERE/'fec-extension.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(fields)
        for row in pool.map(prior.inspect,tasks):
            writer.writerow(row)
            out.flush()
            print(row,flush=True)


if __name__=='__main__':
    main()
