# BlindSpot AI | Fraud review under a fixed budget

**Can a second model find frauds the first model misses without more reviews?** Open [the standalone dashboard](results/dashboard.html) locally. Use the selectors to compare three capacities and three scenarios. The dashboard contains only aggregate data and works offline.

**Private evaluation build** · [Open the interview demo locally](runs/5760e2047cef48868a661010376764df/dashboard.html) · [90-second script](docs/demo.md) · [Release checklist and setup](docs/release.md) · [Test report](docs/test_report.md)

## Reference benchmark

Source tables for the original, frozen and distinct comparisons are [summary](runs/bcb74c0dff4b4180885b6655addd15ba/summary.csv) and [hourly](runs/bcb74c0dff4b4180885b6655addd15ba/hourly.csv).

| Reviews per hour | Total reviews | Risk | Random audit | Disagreement | Newly found / displaced |
|---:|---:|---:|---:|---:|---:|
|10|240|130|124|130|4 / 4|
|25|600|168|166|168|0 / 0|
|50|1,200|177|177|180|3 / 0|

Counts are labeled fraudulent transactions caught out of 211. The final column compares disagreement with risk by matched row identity. At 25 per hour, risk recall was 79.62% and precision 28%. At 50, disagreement recall was 85.31% while precision fell to 15%. The scarce resource is review time. A gain of 12 frauds from 600 more reviews is a separate question from gaining three at fixed capacity.

**Decision:** keep risk ranking as the reference. Validate the second ranking on a longer independent period before recommending a switch. At 50/hour the gain falls to two after exact repeats are removed. Freezing updates still gives three extra detections on the original data. No demonstrated net benefit from learning at that setting. The random audit uses one seed (42). All results are exploratory.

## Exploratory comparisons

| Reviews per hour | Reference risk | Frozen logistic LR02 | Adaptive reserve with one-batch delay |
|---:|---:|---:|---:|
|10|130|127|130|
|25|168|169|168|
|50|177|182|178|

Counts from [fixed-budget totals, Original LR02](runs/f7e93bab01b4482bbf521cd3edbac6f9/totals.csv) and [stability, Original adaptive vs risk](runs/e2b704721e994a49851e665727ddb57b/stability.csv). Different update rules matter. The highest observed count cannot establish future superiority.

## Architecture

```mermaid
flowchart LR
 A[Private verified CSV] --> B[Chronological split]
 B --> C[Day-one fitting]
 C --> D[Hourly policy]
 B -->|Current features| D
 B -->|Held labels| E[Evaluator]
 D -->|Review IDs| E
 E -->|Delayed reviewed labels| D
 E --> F[Aggregate evidence]
 F --> G[Offline demo]
```

[Data card](docs/data_card.md) · [Model card and limitations](docs/model_card.md) · [Interview materials](docs/portfolio.md) · [Verification ledger](docs/full_verification.json)

## Data and evaluation contract

Sources include [split counts](runs/79280bcc616749ffae920937b4f2097b/split_manifest.json), [audit](runs/cff8cedc56004b4fb6810557368dd499/prevalence.csv) and [reference implementation](experiment.py).

[ULB / Worldline credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) via the [TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). European card transactions from September 2013. Consult the provider's terms before redistribution. SHA-256 is pinned in experiment.py.

- 284,807 transactions, 492 fraud labels (0.173%), no missing values. 1,081 exact repeated rows, including the label in matching. Without unique transaction IDs, keep repeats for the main run. Distinct is a retrospective sensitivity check only.
- Time is elapsed seconds. Train on [0, 86400) with 144,786 rows and 281 positives. Evaluate [86400, 172800) with 140,021 rows and 211 positives. The last timestamp is 172792. These windows are relative to the first record, not calendar dates.
- Assume all initial training labels are available. At each hourly batch close, review K rows. Assume perfect labels for only those rows become available at the next batch close. Each policy has independent model state. The offline evaluator sees full labels to count misses. No assumed card, merchant, location, or fraud subtype identifiers.
- Fit scaling on day one for V1–V28 and log(1 + Amount). Clip to ±8, add an intercept and squares. Solve ridge least squares with penalty 100 excluding the intercept. Update sufficient statistics using reviewed rows. Scores rank candidates and are not probabilities. The other ranker omits squares.
- Risk takes top K. The two alternatives take the first K − floor(K/10) and then sample uniformly without replacement or fill from the linear model's highest remaining scores. Disagreement is a ranking heuristic, not calibrated uncertainty. Ties use source order.
- results/audit.csv gives six-hour counts. results/hourly.csv has 648 policy-hours. results/summary.csv has 27 scenarios. Precision = hits / reviews. Recall = hits / frauds. Extra and lost refer to distinct matched transactions compared with Risk at equal budget and variant.
- This is offline research. Reviews, delays and capacity are simulated. A flagged transaction does not establish a prevented loss. Two days cannot validate long-term drift or new fraud families. No live data, external AI calls or automated banking actions.

## Files

experiment.py verifies input, fits models and runs the replay. dashboard.py injects aggregate JSON into report.template. test_replay.py checks selection, invalid budgets, future label isolation and matched accounting. No secrets needed. AI-assisted implementation and documentation.

See [Phase 01 reproduction](docs/reproduction.md) for the tested lock and offline commands. New runs write to runs/<run_id>/ and leave results/ unchanged.
