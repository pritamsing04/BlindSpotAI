# Fraud review investigation

**Fixed disagreement vs Risk ranking · Original · 50 reviews/hour** [A]

The challenger caught 3 more fraud cases than the baseline. Each queue reviewed 1,200 transactions. Of 211 labeled frauds, the challenger caught 180 and the baseline caught 177. The challenger added 3 catches and displaced 0. [A]

The baseline ranks by quadratic ridge. Fixed reserve slots use linear ridge scores to select from the remaining pool.

Across hourly batches the challenger won 3, tied 21 and lost 0. Omitting each six-hour block from scoring left differences from +1 to +3. [A]

The same three-case advantage occurred with frozen scores. The frozen comparison recorded 180 versus 177 catches. [F]

The frozen result gives no evidence that score updates caused the gain. [A, F]

After removing exact repeats, the difference was +2 cases. Excluding the final six hours from that analysis left a difference of +0. [D]

**Limitation.** This previously examined evaluation day cannot establish future gains. Block omissions reuse earlier decisions. They do not measure independent days.

**Next action.** Keep the baseline and compare both queues prospectively on independent days at equal capacity.

## Evidence

[A] Experiment b520fe7967dc430baad4430907b7bece · Original-k50-d1-fixed-vs-risk

[A] `{"hours": [0, 23], "key": {"result_id": "b520fe7967dc430baad4430907b7bece-k50-d1-fixed"}, "run_id": "b520fe7967dc430baad4430907b7bece", "table": "hourly.csv"}`

[A] `{"key": {"comparison_id": "Original-k50-d1-fixed-vs-risk"}, "run_id": "e2b704721e994a49851e665727ddb57b", "table": "stability.csv"}`

[F] `{"hours": [0, 23], "key": {"budget": 50, "policy": "Disagreement", "variant": "Frozen"}, "run_id": "c77c25e4806e4e3da3b8b37cf8c8d6d2", "table": "hourly.csv"}`

[F] `{"key": {"comparison_id": "Frozen-k50-d24-fixed-vs-risk"}, "run_id": "e2b704721e994a49851e665727ddb57b", "table": "stability.csv"}`

[D] `{"hours": [0, 23], "key": {"budget": 50, "policy": "Disagreement", "variant": "Distinct"}, "run_id": "c77c25e4806e4e3da3b8b37cf8c8d6d2", "table": "hourly.csv"}`

[D] `{"key": {"comparison_id": "Distinct-k50-d1-fixed-vs-risk"}, "run_id": "e2b704721e994a49851e665727ddb57b", "table": "stability.csv"}`
