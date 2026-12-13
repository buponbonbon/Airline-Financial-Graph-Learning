"""Reuse the prior raw normalization and reconstruct frozen month posteriors."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--previous',type=Path,required=True,help="The earlier benchmark/external_replay directory")
parser.add_argument('--raw',type=Path,required=True,help="Directory of the earlier archived releases")
parser.add_argument('--out',type=Path,required=True)
args = parser.parse_args()
sys.path.insert(0,str(args.previous.resolve()))
import replay as earlier

paths = defaultdict(lambda:defaultdict(list))
with (args.previous/'manifest.csv').open(newline='') as source:
    for row in csv.DictReader(source):
        file = args.raw / row['file']
        if sha256(file.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f"Archive changed: {file.name}")
        paths[row['site']][int(row['year'])].append(file)

earlier.MONTHS = range(1,13)
args.out.mkdir(parents=True,exist_ok=True)
for site,archive in sorted(paths.items()):
    train,dev,holdout = [earlier.year_cases(sorted(archive[y]),y)[0] for y in (2023,2024,2025)]
    train_issue = earlier.issue_serial(train)
    dev_issue = earlier.issue_serial(dev)
    holdout_ref = holdout.pop("reference").to_numpy()
    m = holdout.issue.dt.month.to_numpy()
    model = earlier.HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,
                                                    early_stopping=False,l2_regularization=1,random_state=716)
    bounds = (earlier.OFFSETS[0],earlier.OFFSETS[-1])
    y = (train.reference.to_numpy()-train_issue).clip(*bounds)
    model.fit(earlier.features(train),y)

    def distribution(rows):
        matrix = np.zeros((len(rows),len(earlier.OFFSETS)))
        matrix[:,model.classes_-bounds[0]] = model.predict_proba(earlier.features(rows))
        return matrix

    raw_dev = distribution(dev)
    dev_index = (dev.reference.to_numpy()-dev_issue).clip(*bounds)-bounds[0]
    losses = [-np.log(earlier.scaled_probabilities(raw_dev,t)[np.arange(len(dev)),dev_index]).mean()
              for t in earlier.TEMPERATURES]
    temperature = earlier.TEMPERATURES[int(np.argmin(losses))]
    retained = m >= 10
    holdout = holdout.loc[retained]
    raw = distribution(holdout)
    posterior = earlier.scaled_probabilities(raw,temperature)
    start = earlier.issue_serial(holdout)
    prediction = start+earlier.OFFSETS[raw.argmax(axis=1)]
    np.savez_compressed(args.out/f'{site}-choices.npz',month=m[retained],cents=holdout.cents.to_numpy(),
                        proposal=prediction, targets=start[:,None]+earlier.OFFSETS,
                        posterior=posterior)
    np.save(args.out/f'{site}-evaluation.npy',holdout_ref[retained])
    print(site,[(i,int((m==i).sum())) for i in (10,11,12)],'temperature',temperature,flush=True)
