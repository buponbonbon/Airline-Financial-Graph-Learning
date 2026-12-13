# Certifying Review Workloads under Dependent Period Errors

This directory contains the research code for Propositions 1–7. The manuscript analyzes fixed review rosters using forecasts, reference months and hypothetical corrections. These results do not measure employee time or field performance. This is a source-only release. No airline ledger, transaction rows, author documents, experimental output tables or local data archives are included here.

## Supporting data

The links below identify the public data providers and archives used in the study. See Online Resource 1 for the sample definitions, time windows, exclusions and additional documentary checks. This repository provides code and a source index. It does not host the underlying transactions or the processed research dataset.

### Main invoice analysis

The 56 site-months cover 93,038 records across nine Finnish municipalities and one Swedish municipality. Each monthly batch counts once, even when evaluated with several forecasts. The 39 configurations in the abstract reuse 29 Finnish site-months.

| Source or repository | Data |
| --- | --- |
| Suomi.fi Open Data, Finland | [Akaa (January–June 2026)](https://avoindata.suomi.fi/data/fi/dataset/akaan-kaupungin-ostolaskut-1-6-2026) |
| Suomi.fi Open Data, Finland | [Mynämäki (January–June 2026)](https://avoindata.suomi.fi/data/fi/dataset/avoindata-suomi-fi-data-fi-dataset-mynamaen-kunta-ostolaskut-1-6-2026) |
| Suomi.fi Open Data, Finland | [Kuopio](https://avoindata.suomi.fi/data/fi/dataset/kuopion-kaupungin-ostolaskuaineisto) |
| Suomi.fi Open Data, Finland | [Sipoo](https://avoindata.suomi.fi/data/fi/dataset/sipoon-kunnan-ostolaskut) |
| Suomi.fi Open Data, Finland | [Valkeakoski (2025)](https://avoindata.suomi.fi/data/fi/dataset/valkeakosken-kaupungin-ostolaskudata-vuodelta-2025) |
| Suomi.fi Open Data, Finland | [Rusko (2025)](https://avoindata.suomi.fi/data/fi/dataset/ruskon-ostolaskudata-2025) |
| Suomi.fi Open Data, Finland | [Ylöjärvi](https://avoindata.suomi.fi/data/fi/dataset/ylojarven-kaupungin-ostolaskut) |
| Municipal finance portal, Finland | [Inkoo](https://www.inkoo.fi/kunta-ja-paatoksenteko/kunnan-operatiivinen-johtaminen/) |
| Municipal finance portal, Finland | [Kirkkonummi](https://kirkkonummi.fi/tietoa-taloudesta/) |
| Supplier invoice register, Sweden | [Tyresö](https://www.tyreso.se/organisation--styrning/fakturor-fakta-och-statistik/sok-leverantorsfakturor.html) |

### Supplementary analyses and benchmark checks

| Source or repository | Data |
| --- | --- |
| 4TU.ResearchData | [BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1) |
| 4TU.ResearchData | [BPI Challenge 2020 collection](https://doi.org/10.4121/uuid:52fb97d4-4588-43c9-9d04-3604d4613b51) |
| 4TU.ResearchData | [Hospital Billing event log](https://doi.org/10.4121/uuid:76c46b83-c930-4798-a1c9-4be94dfeb741) |
| City finance portal, Finland | [Akaa](https://akaa.fi/meidan-akaa/perustietoa/talous/) |
| Wellbeing services county, Finland | [Itä-Uusimaa](https://itauusimaa.fi/etusivu/tietoa-meista/talous/) |
| Cities Index, California, USA | [Dinuba council agenda packets](https://cities-index.com/dinuba/) |
| Scottish Government | [Late invoices](https://www.gov.scot/publications/foi-202600515112/) |
| Portal da Transparência, Brazil | [Expenditure and liquidation records](https://portaldatransparencia.gov.br/download-de-dados/despesas) |
| Federal Election Commission, USA | [Operating expenditures, 2023–2024 (ZIP)](https://www.fec.gov/files/bulk-downloads/2024/oppexp24.zip) |

For Dinuba, use the accounts payable reports in the 2025–2026 council packets. Cities Index may restrict automated access. The original packets are also listed on the [City of Dinuba CivicClerk portal](https://dinubaca.portal.civicclerk.com/). Access and reuse conditions are set by each provider.

## Run the synthetic checks

Use Python 3.12 with NumPy, SciPy and pandas. From the repository root, run the following commands in a disposable checkout. The scripts write their own CSVs to the current directory.

~~~sh
cd annals/benchmark/retention
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=../compatibility:../protection
python frontier.py
python family.py
python general_test.py
~~~

The [two-price algorithm](benchmark/retention/frontier.py) solves the three-period model in Proposition 7. [Fixed-list validation](benchmark/retention/evidence.py) uses a separate method for general calendars with one surviving error. The synthetic checks cover 492 small-instance budget combinations, 11,940 comparisons with the sharp family and 192 general-calendar checks.

## Locate the other implementations

* [Bucketwise bound](benchmark/dependence_bound.py) and [finite-law checks](benchmark/verify_review_bound.py)
* [Network optimization](benchmark/exact_workload/) and [two-sign screening](benchmark/two_sign/)
* [Verification under a survival cap](benchmark/protection/protect.py)
* [Compatibility and individual price formulation](benchmark/compatibility/core.py)
* [Matched profiles](benchmark/compatibility/matched_information.py)
* [Row-retention lower bounds](benchmark/retention/reduce.py) and [prefix controls](benchmark/retention/unprotected.py)

## Reproduction limits

Online Resource 1 describes the public sources, dates, rosters, limitations and numerical tolerances. Scripts for the empirical comparisons require the original public inputs, study-specific forecast caches, roster files and corresponding intermediate outputs. The aggregate audit scripts, such as retention/check.py and compatibility/confirm.py, require the separate result tables. They should not be run on an empty local data directory. Use [requirements.txt](benchmark/requirements.txt) for the broader model environment. Figure scripts additionally require Matplotlib. The earlier demo at the repository root is separate.
