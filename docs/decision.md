# Decision · retain risk ranking and collect independent days

**At 50 reviews per hour, test the fixed reserve prospectively in shadow mode before considering any change.** Keep risk as the operational reference. Hold the first 45 risk slots and let the linear scorer nominate the last five in the trial. This recommendation applies only at this capacity.

On one previously examined evaluation day, fixed disagreement caught 180 of 211 frauds versus 177 at the same 1,200 reviews. It won three hours, tied 21 and lost none. The differences occurred in evaluation hours 1, 19 and 21 (zero-based). The last six hours supplied two of three gains. Omitting that block left one gain. Freezing scores preserved all three gains, so the result does not establish a benefit from feedback.

| Matched comparison | Net | Omit hours 0–5 | Omit 6–11 | Omit 12–17 | Omit 18–23 |
|---|---:|---:|---:|---:|---:|
| Original | +3 | +2 | +3 | +3 | +1 |
| Exact distinct | +2 | +2 | +2 | +2 | 0 |
| Frozen | +3 | +2 | +3 | +3 | +1 |

The original advantage survives all four omissions. Under retrospective exact deduplication all remaining gains come from the final block. Retain the original population as primary because equal records can be separate transactions. At 10 and 25 reviews per hour the original totals tied. Do not generalize the 50-review finding to lower capacities.

**Decision rules.** Retain risk if the challenger ties or loses overall. Collect more independent data if fewer than two blocks contribute positively, any primary omission is nonpositive, or sensitivity results depend on a single block. A non-intervening prospective comparison is appropriate if the primary gain spans multiple blocks, survives all primary omissions and stays positive overall in both sensitivity variants. The 50-review case qualifies for shadow testing, with extra days needed to examine the deduplicated result.

Before collecting outcomes, fix the rule and a 30-day observation window covering weekdays and weekends. Compare identical hourly populations with the same label maturity. Require complete outcome ascertainment for both queues. Review a change only if net catches are positive overall, positive in a majority of days, remain positive after dropping any one week, and capacity never exceeds 50. Treat missing outcomes or unstable results as inconclusive. These are proposed operational criteria, not a power calculation. No trial has been launched.

The adaptive rule never expanded beyond probes. Released evidence was sparse. Thirty random seeds at 50 reviews/hour gave 177.10 catches on average (sample SD 0.305) on the same transactions. This measures policy randomness only. A single day cannot estimate future-day variation or support a significance claim.
