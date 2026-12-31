# BlindSpot AI · transaction data card

**Primary population** — All 284,807 ordered records from the ULB / Worldline dataset on the TensorFlow mirror. See [provenance and access](reproduction.md). Class 1 marks 492 labeled frauds (0.17275%). Class 0 covers 284,315 other records. These are historical labels, not evidence that an intervention would prevent a loss.

Time measures seconds since the first transaction, not local clock time. Blocks are floor(Time / 21,600), from 0 to 7. Day two begins at 86,400 seconds. V1 through V28 are anonymized principal components. Their values do not identify specific behaviors. Amount uses the original monetary units, with no currency assumed. Retain all 1,825 zero amounts, including 27 positives. Zeros are observed values, with no stated reason.

**Sensitivity rules** — All matching uses exact equality of loaded numeric values. Keep the first occurrence in source order across the complete file, including timestamp ties. A removal means an occurrence after the first, not an entire matching group.

| Rule | Key | Rows retained | Positives retained | Rows removed | Positives removed |
|---|---|---:|---:|---:|---:|
| Original | No matching | 284807 | 492 | 0 | 0 |
| Exact | Time, V1–V28, Amount, Class | 283726 | 473 | 1081 | 19 |
| WithTime | Time, V1–V28, Amount | 283726 | 473 | 1081 | 19 |
| WithoutTime | V1–V28, Amount | 275663 | 473 | 9144 | 19 |

Exact uses the outcome and is retrospective only. Repeated purchases or multiple events recorded in one second can share measured values. No transaction ID proves that a repeat is an error. Dropping Time removes another 8,063 rows, all class 0. Keep Original as the primary analysis.

Neither predictor key has conflicting labels or matches across the split. Time alone cannot overlap by construction. These checks cannot establish independence, rule out near duplicates or track the same customers across days. No customer, merchant or demographic identifiers support repeat-customer analysis, merchant attribution or demographic fairness comparisons.

**Reading the charts** — Prevalence ranges from 27/35,851 in hours 30–36 to 69/11,594 in hours 24–30. Two days cannot establish a recurring pattern. Amount histograms show within-class shares in unit bins of ln(1 + Amount), with zeros in the first bin. Quantiles use linear interpolation on untransformed amounts. Empty groups have zero counts and blank quantiles. Rates in CSV files are fractions.

Keep both days' descriptive results in the audit folder only. Day two has been examined. Do not derive model parameters, thresholds or features from these outputs.
