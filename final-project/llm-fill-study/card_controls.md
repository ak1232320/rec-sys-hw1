# Card content controls on additional held-out dates

The November case inspection showed a rank improvement even though Qwen echoed the target and historical cards. Before computing the following comparisons, fix six further evaluation cutoffs: 2021-05-01, 2021-07-01, 2021-08-01, 2022-01-01, 2022-04-01, 2022-07-01. Each 30-day target period is disjoint from the primary study's additional, replay and FKN target periods. Customers may recur. Reuse the full-catalog TF-IDF retriever, card snapshots and paired inference exactly as in the primary protocol.

For each eligible asset retain the original JSON as view one. Compare five variants of view two:

1. Duplicate the original JSON (baseline).
2. Apply the frozen Qwen3-1.7B paraphrase with the course fallback.
3. Always apply a literal English template built only from the six fields. Write each known value with its label; omit missing values. This control needs no model at all.
4. Apply that same template only to the cards Qwen changed. Keep every Qwen echo or fallback identical to the original JSON. This is a diagnostic oracle that uses Qwen's edit mask.
5. Keep that same edit mask and randomly reassign changed text among changed cards in the same asset category on the same date (seed 0). This destroys item-specific correspondence while retaining category, vocabulary and the corpus of second views.

Primary follow-up comparison: true Qwen text versus the template on the identical edit mask. Record its ordinary paired customer-cluster 95% interval. Report all other contrasts, whichever sign. No threshold, coefficient or arm selection on these dates. This follow-up was designed after observing the first study's results; report it separately.

Exploratory diagnostic added after seeing the first window's shuffle result: use a one-hot asset identifier as the second view, which has unit self-similarity and zero cross-asset similarity. For each arm also decompose its actual nDCG credit into gains on repeat and previously unbought assets, using the same full-target ideal DCG for both pieces. These additions do not change the five specified arms or their proposed contrasts.
