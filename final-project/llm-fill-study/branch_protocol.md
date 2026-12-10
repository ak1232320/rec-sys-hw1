# Additional prefix experiment using Starchenko's published cards

Exploratory follow-up, specified after the fill experiment and before scoring any of these prefix variants. The question is whether historical repeat-purchase scores improve when the same supervised ranker also sees generated issuer groups or generated descriptions. This is a different use of the branch's cards from its experiments with descriptions in the fill.

All arms use the same ordered universe of previously bought assets and frozen mE5 fill (lambda 0.03). Reproduce the branch's pointwise L2 logistic regression from its three training cutoffs, using the original 13 standardized features, labelled customers with at least two past assets, and fixed C = 0.01. Dates and card inputs must be strictly as-of. Set each extra text view to unit L2 norm. Fit vocabularies only on unique cards observed on the three training cutoffs. Keep all preprocessing and weights frozen thereafter.

1. Baseline with 13 features.
2. Add TF-IDF unigrams of the original six asset fields.
3. Add to arm 2 one categorical name feature, the first two words of the asset's name.
4. Replace just that categorical feature by the issuer/fund family inferred by Qwen3-32B from the same asset fields.
5. Add a second TF-IDF view to arm 2, from the Qwen3-32B description. Compare to arm 2 and to a second view built from randomly reassigned descriptions (seed 0, same manifest). Exact hash match required for generated inputs. An unavailable description falls back to the original text, an unknown issuer to the deterministic name.

Use six replay and six additional windows from protocol.md; the additional windows have already been scored with unrelated fill methods. Rank all 500 FKN customers using only their histories, including those who do not buy later. Verify each FKN arm with the course checker. Other windows only need explicit predictions for the later buyers because the metric assigns exactly zero to an empty target. Report every arm, all-warm equal-window macro and paired customer-cluster intervals. The additional analysis is exploratory; its intervals are descriptive. These text features are computed once per card and do not require an LLM call for each customer.
