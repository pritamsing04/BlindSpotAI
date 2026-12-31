For the complete Phase 12 run follow [fresh setup and reproduction](release.md).

# Reproduce BlindSpot AI

From the implementation root on macOS arm64, with Python 3.12 on PATH, use a fresh environment for a new checkout.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check
python -W error -m unittest -v tests.test_phase_01
python -W error -m unittest discover -v
python experiment.py --validate-only
python experiment.py --offline --validate-only
python experiment.py --offline
python experiment.py --offline
```

For a fully offline run use the already provisioned environment and cached data. Skip installation and the online validation command. The first online validation fetches only on cache miss. The default python experiment.py still performs the full replay. Pass --csv PATH to choose another cache location. Missing offline files or invalid files fail before fitting. Investigate mismatches separately and preserve the original. Downloads use three attempts for I/O errors, 30-second socket timeout, 1 and 2 second backoff and same-directory hard-link publication after validation. Use a filesystem supporting hard links. No checksum retries.

## Input contract

The [TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) identifies Worldline and ULB, links the [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and uses this mirror.

https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

[Provider metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) lists Open Database and Database Contents terms. Public redistribution clearance remains pending. Keep the CSV private and consult the provider before sharing. Raw rows are excluded. The shipped experiment pin is 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89. A match verifies identity with this reference, without independent publisher authentication. Cache timestamps do not establish original retrieval time.

Expect 31 finite numeric columns in order. Time is nondecreasing elapsed seconds from 0 through 172792, V1 through V28 are anonymized features, Amount is nonnegative and Class is 0 or 1. The digest constrains the exact amount range without guessing a business ceiling. No sorting or repairs. Train below 86400 seconds and evaluate the next 24 hourly batches. Seed 42, budgets 10, 25 and 50, reviewed feedback after one hour or 24 hours for Frozen. Distinct removes exact repeats. Day two has already been examined.

## Output contract

Each command prints runs/<run_id>. The immutable reference is results/. Validation writes data_manifest.json with source URL, nullable retrieval UTC, bytes, SHA-256, counts, code and reference hashes, environment, run lineage and configuration. Independent runs have no parents. Full replay also writes comparison.json with expected and observed split counts and row counts and equality flags per table. Any table mismatch fails the command. Compare CSV bytes directly with cmp for a stricter check.

- audit.csv contains six_hour_block, rows, frauds and repeats.
- hourly.csv contains variant, budget, policy, hour, pool, frauds, reviews, hits, extra and lost.
- summary.csv aggregates by variant, budget and policy and adds precision_pct, recall_pct, missed and false_alerts.
- dashboard.html renders the aggregate tables using dashboard.py and report.template.

test_replay.py covers queue selection, invalid budgets, future labels and accounting. tests/test_phase_01.py covers validation, transfers, cache reuse and failure before fitting. Tests use no live requests.
