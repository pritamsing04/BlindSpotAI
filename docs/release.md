# Private release checklist

## Clean setup

Extract the private archive. In its BlindSpotAI directory, use Python 3.12 on Apple Silicon. Only dependency installation needs package access.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --disable-pip-version-check --no-cache-dir -r requirements.lock
python -m pip check
```

## Without data or credentials

```sh
python -m unittest -v tests.test_phase_12
python -m unittest discover -v
python -W error offline_tests.py
python -W error release.py --check
```

The CI job separates installation from discovery. A Python audit hook blocks normal socket calls and private CSV opens during tests. This is a regression check, not a system sandbox. The release check reads pinned aggregates, reconstructs the inline demo and checks for external assets. In a checkout it scans index and HEAD blobs too. Matching hashes verify snapshot identity. Pattern checks cannot guarantee detection of every possible secret.

## Optional full verification

Supply the authorized cache at data/creditcard.csv or use the first command below for a permitted mirror download on cache miss. Omit that first command for strictly offline use. See [data access](reproduction.md).

```sh
python experiment.py --validate-only
python experiment.py --offline --validate-only
python -W error reproduce.py --full
```

The verifier checks the source digest, runs the original experiment offline and executes each subsequent phase through demo.py. Each command writes a fresh directory. Downstream programs read their original validated parent IDs. This checks each stage independently against frozen anchors. No new lineage is substituted. The printed verification run contains verification.json with environment, seeds, code hashes and a steps array of module, new run ID, reference ID and table hashes. Require zero exit and a final demo match. Compare CSV values as strings except generated IDs and resource measurements, JSON except generated IDs and freeze time, and rendered files byte for byte. See [actual verification](full_verification.json).

## Package locally

```sh
python -W error release.py --build
```

- [x] Review the explicit source list and hash-pinned aggregate inventory. Exclude private rows, predictions, model binaries, credentials and planning files.
- [x] Test the clean environment and aggregate dashboard. Inspect the two archives and compare their members to the approved bytes.
- [x] Open site/index.html offline using the [demo script](demo.md). The static copy is identical to the browser-tested build.
- [ ] Confirm redistribution and attribution obligations for any public assets. No permission to distribute the dataset is assumed.
- [ ] Verify native browser file saving in a writable folder and run hosted CI if authorized.
- [ ] Obtain explicit approval for any push, public release or deployment.

The printed runs directory contains private/BlindSpotAI, site, their ZIP archives, Release-Report.md and manifest.json. The manifest records parent IDs, source and archive SHA-256 hashes, software and build configuration. Packaging uses no randomness except unique run IDs. Keep the entire directory private.
