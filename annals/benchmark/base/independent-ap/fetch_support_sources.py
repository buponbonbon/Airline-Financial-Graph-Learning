"""Fetch the public source files pinned in the transfer experiment manifest."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen


def fetch(root, row):
    destination = root / row["local_path"]
    if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == row["sha256"]:
        return str(destination)
    request = Request(row["url"], headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    with urlopen(request, timeout=24) as response:
        data = response.read()
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Source contents changed for {row['local_path']}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return str(destination)


def main(root):
    with (root / "source_manifest.csv").open(newline="") as handle:
        sources = list(csv.DictReader(handle))
    with ThreadPoolExecutor(max_workers=4) as workers:
        print("Verified source files:", len(list(workers.map(lambda row: fetch(root, row), sources))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
