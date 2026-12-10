# FAR-Trans matched experiments after the pre-defence

Fixed before scoring the six additional windows. All methods predict purchases. Data, eligible assets, buy histories, users, repeat policy and binary nDCG@10 follow the course starter. No user is selected by future buying activity. Each period contributes equal weight to the mean. No fitting, coefficient selection or stopping on the six new windows or the FKN example.

| Evaluation | Windows |
|---|---|
| Prior result replay | 2021-06-01, 2021-09-01, 2021-12-01, 2022-03-01, 2022-06-01, 2022-09-01, each 30 days |
| Additional temporal evaluation | 2021-11-01, 2022-02-01, 2022-05-01, 2022-08-01, 2022-10-01, 2022-11-01, each 30 days |
| Package check | FKN, its 500 users and 60-day target. The team already knows this package. |

The six additional target windows do not overlap each other, the six replay target windows or the FKN target period. These are retrospective tests within the same bank. The last two occur after the final HW3 target window.

## Two primary comparisons

1. **Does the assignment of frozen Qwen3-Embedding-0.6B vectors carry a signal in the fill?** Keep the Latest Buy prefix, count-weighted history, eligible pool, ties and the HW3 weight 0.75 on log(1 + distinct buyers). Compare the genuine text-to-vector assignment with the mean of five permutations of the same vector table, seeds 0 through 4. Compare separately to pure popularity and mE5 with its frozen weight 0.03.
2. **Does a Qwen3-1.7B paraphrase of the asset card help a fixed TF-IDF retrieval system?** Compare the raw JSON card with the same card plus a second, separately normalized TF-IDF view of its Qwen paraphrase, on the full eligible universe. Duplicating the raw view produces the raw control. Use the same history pooling, ranking and tie rule. Also compare an inexpensive deterministic second view listing the six original values; this tests whether merely removing the JSON field names is enough.

Use the existing frozen Kaggle generations and embeddings. Cache lookup is by exact as-of input text. A missing/invalid paraphrase uses the source document, and a missing frozen vector yields zero semantic score for that item. Report coverage. Both primary deltas get client-cluster bootstrap intervals at 97.5% (Bonferroni for two tests, familywise 95%). Report ordinary 95% intervals, each period's delta, and effects over the two latest periods. A positive delta against shuffled vectors alone establishes assignment information, not superiority to the best deployable method.

## New variants fixed for the same run

- **Checked paraphrase.** Fall back to the source card when Qwen introduces a numeric token absent from the card. Compare with ordinary paraphrases and raw cards. This checks one elementary error class.
- **Soft recency.** Combine the ranks of the Latest Buy list (top ten followed by remaining popularity order) and the text ranking with reciprocal rank fusion, 1/(10 + recency rank) + 0.5/(10 + text rank). Swap only the text view.
- **Twenty popular unseen candidates.** Keep the repeat prefix. Take the same 20 previously unbought popular eligible assets, then sort them by each semantic score (Qwen embedding, mE5, raw TF-IDF or raw plus paraphrase). Compare with the initial shortlist order.
- **Add text to strong mE5 fill.** Keep the repeat prefix and the same top 20 of the frozen mE5 plus popularity method. Rerank only this shortlist by reciprocal rank fusion with the original or Qwen-enriched card using the same weights as above. Compare both with the untouched shortlist.

New variants are secondary. Report all of them, regardless of sign. A fresh cohort would be needed to confirm a later choice among variants. FKN is a cross-check and does not select a team submission.
