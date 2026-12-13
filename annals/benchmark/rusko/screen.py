"""Download latest official files and record only schema fields."""
import csv
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen

from openpyxl import load_workbook

HERE=Path(__file__).parent

def listings():
    chosen={}
    for f in ('fin-1','fin-2','fin-3','hri'):
        for entry in json.loads((HERE/'catalog'/f).read_bytes())['result']['results']:
            name=entry['name']
            if any(x in name for x in ('akaa','valkeakos','mynama','sipoon','kuopion','espoon','tyreso','vantaan')):
                continue
            options=[]
            for r in entry['resources']:
                label=' '.join((name,r.get('name') or '',r.get('url') or ''))
                suffix=(r.get('format') or '').upper()
                if re.search(r'\b2025\b',label) and suffix in ('XLSX','CSV','XLS'):
                    priority=(not any(x in label.lower() for x in ('laaja','tarkka','ostolasku')),suffix=='XLS',r['url'])
                    options.append((priority,r,suffix))
            if options:
                _,r,suf=min(options,key=lambda k:k[0])
                chosen[name]=(name,r['url'],suf,entry.get('license_id'),entry.get('title'))
    return sorted(chosen.values())

def preview_csv(data):
    preview=data[:48000]
    for enc in ('utf-8-sig','cp1252','utf-16','latin1'):
        try: text=preview.decode(enc)
        except UnicodeError: continue
        first=[l for l in text.splitlines()[:10] if l.strip()]
        if not first: continue
        for header in first[:4]:
            delimiter=max((';',',','\t'),key=lambda mark:header.count(mark))
            fields=next(csv.reader([header],delimiter=delimiter))
            if len(fields)>=4:
                return [['csv',1,fields]]
    return []

def preview_excel(data):
    work=load_workbook(io.BytesIO(data),data_only=True,read_only=True)
    sample=[]
    for w in work.worksheets[:3]:
        for i,row in enumerate(w.iter_rows(max_row=8,values_only=True)):
            labels=[str(v).strip() for v in row if isinstance(v,str) and v.strip()]
            if len(labels)>5 and any(re.search(r'(päiv|lasku|tosite|summa|faktura)',x,re.I) for x in labels):
                sample.append([w.title,i+1,labels])
                break
    work.close()
    return sample

def fetch(item):
    key,url,suffix,lic,title=item
    dest=HERE/'raw'/f'{key}-screen-2025.{suffix.lower()}'
    try:
        if not dest.exists():
            req=Request(quote(url,safe=":/?&=%#;+@"),headers={'User-Agent':'Publisher dataset verification'})
            with urlopen(req,timeout=35) as f:
                data=f.read(45_000_001)
            if len(data)>45_000_000:
                raise ValueError('header-screen size limit exceeded')
            dest.write_bytes(data)
        else:
            data=dest.read_bytes()
        headers=(preview_csv if suffix=='CSV' else preview_excel)(data)
        print(key,len(data),headers,flush=True)
        return [key,url,suffix,lic,title,headers,'']
    except Exception as e:
        print(key,str(e),flush=True)
        return [key,url,suffix,lic,title,[],str(e)]

if __name__=='__main__':
    (HERE/'raw').mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(fetch,listings()))
    (HERE/'screened.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
