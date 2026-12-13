"""Extract dated paid-invoice rows from the Dinuba council packet transcriptions."""

import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
import re

import pandas as pd


DAY = r"\d{1,2}/\d{1,2}/\d{2,4}"
MONEY = r"\(?-?\d[\d,]*\.\d{2}\)?"
PAID = re.compile(r"Paid by (?:Check|EFT)\s*#\s*([\w-]+)", re.I)
LINE = re.compile(rf"\s*((?:{DAY}\s+){{4,5}})({MONEY})(?=\s|$)")
VENDOR = re.compile(r"\bVendor\s+(\d+)\s*-\s*")
REPORT = re.compile(
    rf"Accounts Payable Invoice Report\s+(G/L|Invoice) Date Range\s+({DAY})\s*-\s*({DAY})"
)
FIELDS = ["vendor", "check", "issue", "received", "ledger", "paid", "cents"]
HISTORY_FIELDS = [field for field in FIELDS if field != "received"]


class PacketText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "div", "p", "td", "tr"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"div", "p", "td", "tr"}:
            self.parts.append(" ")


def parse_date(token):
    return datetime.strptime(token, "%m/%d/%y" if len(token.split("/")[-1]) == 2 else "%m/%d/%Y").date()


def parse_packet(path, accounts):
    packet = PacketText()
    packet.feed(path.read_text())
    flat = " ".join("".join(packet.parts).split())
    reports = list(REPORT.finditer(flat))
    meeting = datetime.strptime(path.stem, "%Y-%m-%d").date()
    rows = []
    history = []
    last_vendor = None
    last_window = None
    for i, report in enumerate(reports):
        stop = reports[i + 1].start() if i + 1 < len(reports) else len(flat)
        page = flat[report.end():stop]
        window = report.groups()
        if window != last_window:
            last_vendor = None
        last_window = window
        start, end = map(parse_date, window[1:])
        vendors = iter(VENDOR.finditer(page))
        next_vendor = next(vendors, None)
        for status in PAID.finditer(page):
            accounts["paid_status"] += 1
            while next_vendor is not None and next_vendor.start() < status.start():
                last_vendor = int(next_vendor[1])
                next_vendor = next(vendors, None)
            line = LINE.match(page, status.end())
            if line is None:
                accounts["unparsed_paid_payload"] += 1
                continue
            dates = line[1].split()
            try:
                parsed = list(map(parse_date, dates))
            except ValueError:
                accounts["invalid_calendar_date"] += 1
                continue
            issue, due, ledger, *remaining = parsed
            paid = remaining[-1]
            received = remaining[0] if len(remaining) == 2 else None
            if last_vendor is None:
                accounts["unidentified_vendor"] += 1
                continue
            expected_window = ledger if window[0] == "G/L" else issue
            amount = line[2].replace(",", "").replace("(", "-").replace(")", "")
            cents = int(Decimal(amount) * 100)
            method = status[0].split("#")[0].strip().lower()
            check = method + " " + status[1]
            if received is None:
                accounts["four_date_paid_payload"] += 1
                # The issue and payment dates are at the ends of the date block.
                # Matching due and ledger dates plus the printed ledger window
                # identify the standard four-date line with a blank receipt.
                if (window[0] == "G/L" and due == ledger and start <= ledger <= end
                        and issue <= paid <= meeting and cents > 0):
                    history.append((last_vendor, check, issue, ledger, paid, cents, meeting))
                continue
            if not (start <= expected_window <= end and issue <= received <= paid <= meeting):
                accounts["date_order_or_report_range"] += 1
                continue
            if cents <= 0:
                accounts["nonpositive_amount"] += 1
                continue
            rows.append((last_vendor, check, issue, received, ledger, paid, cents, meeting))
    accounts["report_headings"] += len(reports)
    return rows, history


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    root = args.parse_args().root
    by_packet = {}
    rows = []
    extra = []
    for path in sorted((root / "packets").glob("*.html")):
        counter = Counter()
        records, history = parse_packet(path, counter)
        by_packet[path.stem] = {"eligible_before_deduplication": len(records),
                                "extra_history_before_deduplication": len(history), **counter}
        rows.extend(records)
        extra.extend(history)
    accepted = pd.DataFrame(rows, columns=[*FIELDS, "meeting"])
    # Reports can reappear in a later packet. Never use that later date as an earlier witness.
    intervals = accepted.sort_values("meeting").drop_duplicates(FIELDS)
    intervals = intervals.sort_values(["received", "vendor", "cents", "meeting"]).reset_index(drop=True)
    intervals.to_csv(root / "invoices.csv", index_label="id")
    history = pd.concat([intervals[[*HISTORY_FIELDS, "meeting"]],
                         pd.DataFrame(extra, columns=[*HISTORY_FIELDS, "meeting"])])
    history = history.sort_values("meeting").drop_duplicates(HISTORY_FIELDS)
    history.to_csv(root / "history.csv", index=False)
    packet_report = pd.DataFrame.from_dict(by_packet, orient="index").fillna(0).astype(int)
    packet_report.to_csv(root / "parser_log.csv", index_label="packet")
    print(packet_report.sum().to_string())
    print("Duplicates removed", len(accepted) - len(intervals))
    print("Distinct expanded historical records", len(history))
    print("Eligible by receipt year", intervals.received.map(lambda day: day.year).value_counts().to_dict())
    print("Packet-years", intervals.meeting.map(lambda day: day.year).value_counts().to_dict())


if __name__ == "__main__":
    main()
