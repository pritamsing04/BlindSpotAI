# Private interview notes

**Why compare at equal capacity?** More reviews can increase detections without improving ranking. At 50 per hour both queues used 1,200 reviews and caught 177 versus 180 of 211 frauds.

**Can a tie hide a change?** At 10 per hour both caught 130. Four additional catches replaced four that risk alone caught. Matching transactions exposed the trade.

**Did learning explain the extra catches?** Frozen scores gave the same three-case gain. Exact deduplication reduced the gain to two. I would test on more periods before changing the policy.

All three answers use [reference summary by variant and budget](../runs/bcb74c0dff4b4180885b6655addd15ba/summary.csv). [90-second walkthrough](demo.md)

## Proposed GitHub description

Offline Python replay for comparing fraud review queues under equal hourly limits, with delayed feedback and an aggregate dashboard.

## Resume

- Built a reproducible Python fraud-review simulation comparing ranking policies at equal capacity, tracing added and displaced cases and testing sensitivity to duplicate rows and feedback delays.

## LinkedIn draft

What changes when investigators can review only a fixed number of transactions? In BlindSpot AI, two queues tied on total fraud detections yet caught different cases. I built an offline demo to show that trade-off and tested whether feedback explained the results. The next step would be validation across independent periods.
