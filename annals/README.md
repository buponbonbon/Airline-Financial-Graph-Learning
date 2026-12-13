# Certifying Review Workloads under Dependent Period Errors

This directory contains the research code for Propositions 1–7. The manuscript analyzes fixed review rosters using forecasts, reference months and hypothetical corrections. These results do not measure employee time or field performance. This is a source-only release. No airline ledger, transaction rows, author documents, experimental output tables or local data archives are included here.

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
