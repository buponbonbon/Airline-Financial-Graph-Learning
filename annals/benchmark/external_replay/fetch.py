"""Fetch official public archives with a bounded worker pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


def fetch(row):
    path = Path('raw') / row['file']
    if not path.is_file():
        for attempt in range(3):
            try:
                with urlopen(row['url'], timeout=35) as response:
                    data = response.read()
                path.write_bytes(data)
                break
            except OSError as error:
                if attempt == 2:
                    return path.name, str(error)
    return path.name, sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest')
    parser.add_argument('--year')
    args = parser.parse_args()
    Path('raw').mkdir(exist_ok=True)
    with open(args.manifest, newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if not args.year or r['year'] == args.year]
    with ThreadPoolExecutor(max_workers=6) as workers:
        for filename, digest in workers.map(fetch, rows):
            print(filename, digest, flush=True)
