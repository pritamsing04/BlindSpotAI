# BlindSpot AI · 90-second interview demo

Open the offline dashboard in Chrome. No server, accounts or dataset are required. Start with Reference replay, Original and 50 reviews per hour.

## 0–20 seconds · The question

“If fraud investigators can review only 50 transactions each hour, can a second ranking find more fraud without adding work? I replayed historical transactions in hourly batches. Both queues reviewed 1,200 cases. The risk queue caught 177 of 211 frauds. The challenger caught 180.”

## 20–40 seconds · Show the tie

Change Reviews / hour to 10 and point to Added and Displaced.

“Both lines finish at 130, but the queues caught different cases. The challenger found four frauds the original queue missed and gave up four it caught. We can only see that exchange by matching individual transactions. The dashboard exports hourly counts without revealing those transactions.”

## 40–60 seconds · Test the finding

Return to 50 and select Frozen, then Exact repeats removed.

“The three-case gain remains when model scores are frozen. Removing exact repeats leaves two extra catches. Excluding the final six hours of that sensitivity check leaves a tie. One evaluation day is too little to recommend switching.”

## 60–75 seconds · Try feedback

Select Experimental runs, Adaptive reserve and 24 hours.

“The adaptive policy still probes periodically while feedback is delayed. Here it catches 178, one more than risk. Earlier controls showed that scheduled probes alone achieved the same total.”

## 75–90 seconds · Put a value on the assumption

Return to Reference replay, Original, 50. Select 2 units per review and 50% recovery.

“The additional flagged amount is 26.36 source units. Assuming half can be recovered gives a modeled difference of 13.18. We don’t know actual recoveries. I’d compare the queues on independent days before changing policy.”

Open the investigation memo for the limitations or export the filtered CSV to explain an hour. Use Tab for controls, arrow keys for options and Space or Enter to open disclosures.
