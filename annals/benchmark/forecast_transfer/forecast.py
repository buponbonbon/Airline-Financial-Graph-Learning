"""Chronological municipal forecast and supplier-recurrence evaluation inputs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'annals-new-publishers-2026-12-11'
ARMS = ('legacy','ordered','recurrence','recurrence_fixed')
SITES = ('inkoo','kirkkonummi','ylojarvi')
TEMPERATURES = (.65,.8,1.,1.25,1.6,2.)
STRENGTHS = ((8.,4.,8.),(16.,8.,8.),(32.,16.,16.),(np.inf,np.inf,np.inf))
OFFSETS = np.arange(-6,7)
PDF_DATES = re.compile(r'(?P<voucher>\d{5,12})\s+(?P<posted>\d{1,2}\.\d{1,2}\.\d{4})\s+'
                       r'(?P<issued>\d{1,2}\.\d{1,2}\.\d{4})(?=\s+)')
PDF_MONEY = re.compile(r'(?<!\S)-?\d{1,3}(?: \d{3})*,\d{2}\s*$')
ORG_ID = re.compile(r'(?<!\d)\d{7}-\d(?!\d)')


def load_rusko(benchmark):
    candidates = (benchmark / 'rusko', PREVIOUS)
    for folder in candidates:
        if (folder / 'rusko.py').is_file():
            sys.path.insert(0,str(folder))
            import rusko
            return rusko
    raise FileNotFoundError('The Rusko benchmark module is required.')


def pdf_archive(path, year, earlier):
    text = subprocess.run(['pdftotext','-layout',str(path),'-'],
                          check=True,capture_output=True).stdout.decode()
    prefix = re.compile(fr'^\s*{year}\s+\d{{2,3}}\s+')
    parsed = defaultdict(list)
    counter = Counter()
    for line in text.splitlines():
        if not prefix.match(line):
            continue
        counter['input_lines'] += 1
        dates, money = PDF_DATES.search(line), PDF_MONEY.search(line)
        if dates is None or money is None:
            continue
        issue, posted = (earlier.source_date(dates[k]) for k in ('issued','posted'))
        cents = earlier.signed_cents(money[0])
        if issue is None or posted is None or cents is None:
            continue
        found = ORG_ID.search(line,dates.end(),money.start())
        supplier = sha256(found[0].encode()).hexdigest() if found else ''
        parsed[dates['voucher']].append((issue,posted,cents,supplier))
        counter['parsed_lines'] += 1
    if counter['input_lines']==0 or counter['parsed_lines'] < .995*counter['input_lines']:
        raise ValueError(f'PDF parse below the registered 99.5% threshold: {path.name}')
    rows = []
    for voucher in sorted(parsed):
        issues, books, amounts, suppliers = zip(*parsed[voucher])
        months = {12*b.year+b.month-1 for b in books}
        known = {s for s in suppliers if s}
        if len(set(issues))!=1 or len(months)!=1 or len(known)>1:
            counter['conflicting_cases'] += 1
        elif issues[0].year!=year:
            counter['outside_cases'] += 1
        elif (cents := sum(amounts))==0:
            counter['zero_cases'] += 1
        else:
            rows.append((issues[0],months.pop(),cents,next(iter(known),'')))
    frame = pd.DataFrame(rows,columns=['issue','reference','cents','supplier'])
    frame['issue'] = pd.to_datetime(frame.issue)
    return frame,dict(counter)


def input_frames(site, root, benchmark, rusko, kit):
    import replay as earlier

    with (HERE/'sources.csv').open(newline='') as source:
        files = {int(r['year']):r for r in csv.DictReader(source) if r['site']==site}
    paths = {year:root / entry['path'] for year,entry in files.items()}
    for year, path in paths.items():
        rusko.check_file(path,files[year]['sha256'])
    if site=='rusko':
        layout = rusko.field_positions(paths[2023],earlier.FIELDS)
        if layout != rusko.field_positions(paths[2025],earlier.FIELDS):
            raise ValueError('Adjacent Rusko workbooks differ by layout.')

        def rows(path):
            return (rusko.read_2024(path,layout,earlier)
                    if path==paths[2024] else earlier.archive_rows(path))

        source = SimpleNamespace(archive_rows=rows,source_date=earlier.source_date,
                                 signed_cents=earlier.signed_cents)
    else:
        source = earlier
    frames, counts = [], []
    for y,path in sorted(paths.items()):
        df,stats = (pdf_archive(path,y,earlier) if path.suffix=='.pdf'
                    else kit.prep.normalize([path],y,source))
        if y<2025:
            choose = df.reference.lt(12*(y+1))
        else:
            months = range(1,12) if site=='rusko' else (10,11)
            choose = df.issue.dt.month.isin(months)
        keep = df.loc[choose].sort_values('issue',kind='stable').reset_index(drop=True)
        assert not keep.empty
        frames.append(keep)
        counts.append(dict(site=site,year=y,used=len(keep),supplied_ids=int(keep.supplier.ne('').sum()),
                           **stats))
    return frames,counts


def feature_frame(frame, earlier):
    table = pd.DataFrame(earlier.features(frame),index=frame.index)
    table.columns = [f'x{j}' for j in table.columns]
    table['supplier'] = frame.supplier.mask(frame.supplier.eq(''),'unidentified')
    return table


def classes(frame, earlier):
    return (frame.reference.to_numpy()-earlier.issue_serial(frame)).clip(-6,6)+6


def history_keys(frame):
    days = (frame.issue.dt.days_in_month-frame.issue.dt.day).to_numpy()
    windows = np.digitize(days,[4,10])
    for supplier,value,window in zip(frame.supplier,frame.cents,windows):
        if supplier:
            yield ((supplier,int(window),value<0),(supplier,int(value)),
                   (supplier,int(value),int(window)))
        else:
            yield (None,None,None)


def dictionaries(frame, y):
    banks = [defaultdict(lambda:np.zeros(len(OFFSETS))) for _ in range(3)]
    for keys,offset in zip(history_keys(frame),y):
        for look,key in zip(banks,keys):
            if key is not None:
                look[key][offset] += 1
    return banks


def history_counts(frame, banks):
    empty = np.zeros(len(OFFSETS))
    keys = list(history_keys(frame))
    return [np.vstack([look.get(k[j],empty) for k in keys]) for j,look in enumerate(banks)]


def recurrence(prior, counts, strengths):
    prob = prior
    for observed,size in zip(counts,strengths):
        if np.isfinite(size):
            prob = (size*prob+observed)/(size+observed.sum(axis=1,keepdims=True))
    return prob


def capped_weights(cents):
    value = np.abs(cents).astype(float)
    return np.minimum(value,np.quantile(value,.95))


def fit_new(train, dev, test, earlier):
    from catboost import CatBoostClassifier

    y, y_dev = classes(train,earlier),classes(dev,earlier)
    w_train,w_dev = (capped_weights(t.cents.to_numpy()) for t in (train,dev))
    model = CatBoostClassifier(iterations=320,depth=6,learning_rate=.06,l2_leaf_reg=6.,
                               loss_function='MultiClass',has_time=True,random_seed=716,
                               allow_writing_files=False,verbose=False,thread_count=1)
    model.fit(feature_frame(train,earlier),y,cat_features=['supplier'],
              sample_weight=w_train/w_train.mean())

    def probabilities(frame):
        p = np.zeros((len(frame),len(OFFSETS)))
        p[:,model.classes_.astype(int)] = model.predict_proba(feature_frame(frame,earlier))
        return p

    dev_raw,test_raw = probabilities(dev),probabilities(test)
    bank = dictionaries(train,y)
    development = history_counts(dev,bank)
    past = pd.concat([train,dev],ignore_index=True)
    selected = history_counts(test,dictionaries(past,classes(past,earlier)))
    scored = []
    for temperature in TEMPERATURES:
        posterior = earlier.scaled_probabilities(dev_raw,temperature)
        for index, regularization in enumerate(STRENGTHS):
            calibrated = recurrence(posterior,development,regularization)
            loss = -np.average(np.log(calibrated[np.arange(len(y_dev)),y_dev]),weights=w_dev)
            scored.append((float(loss),temperature,index))
    for arm, pool in (('ordered',[r for r in scored if r[2]==len(STRENGTHS)-1]),
                      ('recurrence',scored)):
        score,t,j = min(pool)
        posterior = recurrence(earlier.scaled_probabilities(test_raw,t),selected,STRENGTHS[j])
        targets = earlier.issue_serial(test)[:,None]+OFFSETS
        proposal = targets[np.arange(len(test)),posterior.argmax(axis=1)]
        diagnostics = dict(dev_loss=score,temperature=t,prior_strengths=str(STRENGTHS[j]),
                           exact_signature_available=int(np.count_nonzero(selected[1].sum(axis=1))))
        yield arm,proposal,targets,posterior,diagnostics


def prepare_site(task):
    base, raw, benchmark, site = task
    rusko = load_rusko(benchmark)
    kit = rusko.benchmark(benchmark)
    import replay as earlier

    (train,dev,test),inputs = input_frames(site,raw,benchmark,rusko,kit)
    truth = test.pop('reference').to_numpy()
    (base/'labels').mkdir(parents=True,exist_ok=True)
    np.save(base/'labels'/f'{site}-evaluation.npy',truth)
    month = test.issue.dt.month.to_numpy()
    cents = test.cents.to_numpy()
    legacy = next((p,t,q,d) for arm,p,t,q,d in kit.prep.predict(train,dev,test,earlier)
                  if arm=='vendor')
    p,t,q,d = legacy
    options = [('legacy',p,t,q,dict(dev_loss=d[0],temperature=d[1],prior_strengths=str(d[2])))]
    options.extend(fit_new(train,dev,test,earlier))
    _,_,t,q,d = options[-1]
    options.append(('recurrence_fixed',p,t,q,d))
    metrics = []
    for arm,p,t,q,info in options:
        folder = base/'choices'/arm
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/f'{site}-choices.npz',month=month,cents=cents,
                            proposal=p,targets=t,posterior=q)
        metrics.append(dict(site=site,arm=arm,**info))
    print(site,[(r['year'],r['used'],r['supplied_ids']) for r in inputs],
          [(m['arm'],round(m['dev_loss'],4),m['prior_strengths']) for m in metrics],flush=True)
    return inputs,metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',required=True,type=Path)
    p.add_argument('--raw',type=Path,default=HERE/'raw')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--sites',nargs='+',choices=(*SITES,'rusko'),default=['rusko',*SITES])
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    tasks = [(args.out,args.raw,args.benchmark.resolve(),site) for site in args.sites]
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(prepare_site,tasks))
    pd.DataFrame([r for x,_ in results for r in x]).to_csv(args.out/'source-counts.csv',index=False)
    pd.DataFrame([r for _,x in results for r in x]).to_csv(args.out/'fitting.csv',index=False)


if __name__=='__main__':
    main()
