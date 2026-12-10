# Does a Qwen paraphrase help predict the next asset purchase?

<div class="byline"><strong>GSB · LLM4Rec Final Project</strong><br>Team 4 (“name”) · Aleksei Kosychev, Konstantin Patrushev and Mark Starchenko</div>

**Abstract.** We tested whether adding a Qwen3-1.7B paraphrase of an asset card improves a fixed TF-IDF recommender for warm FAR-Trans customers. The augmented retriever scored higher on all {{derived:dates_better}} evaluation dates. Across the first six dates, mean nDCG@10 increased from **{{a:ndcg/full_raw|.6f}} to {{a:ndcg/full_para|.6f}}**. In six follow-up windows, {{derived:repeat_share|.0%}} of its gain over the original cards came from repeat purchases. A history-based system achieved higher absolute accuracy. We selected repeat-purchase regression with mE5 fill for the team method. On the FKN example package it scored **{{ev:metrics/ndcg_at_10|.10f}}**.

## 1. One intervention in a fixed retriever

The GSB project asks teams to rank ten assets a customer may buy, using only information available on the prediction date [3]. We use FAR-Trans transaction records [1] and define success as retrieving a purchase made in the next 30 days. LLM-Rec [2] enriches item text for recommendation. The course Encoder adapts this idea to asset cards and TF-IDF. We test whether the extra text improves retrieval across dates and identify which purchases account for the gain.

Each card contains the name, category, subcategory, sector, industry and market available before the cutoff. The **control** encodes the original card twice. The **treatment** replaces its second copy with Qwen’s rendering of the same six fields. Each view has its own TF-IDF vocabulary, is L2-normalized and receives equal weight. The customer profile weights previously bought assets by purchase count. Both arms rank the same eligible catalog by cosine similarity, break ties by ISIN after rounding to 12 decimal places, and return ten assets. Previously bought assets remain eligible.

## 2. The paired result across dates

| Evaluation set | Customer-windows | With purchases | Original card | Original + Qwen | Paired difference (interval) |
|---|---:|---:|---:|---:|---|
| First six windows | {{a:user_windows|,d}} | {{a:buyer_windows|,d}} | {{a:ndcg/full_raw|.6f}} | {{a:ndcg/full_para|.6f}} | **{{a:contrasts/generated_card/delta|+.6f}}** {{a:contrasts/generated_card/ci97.5|interval}} |
| Six follow-up windows | {{f:user_windows|,d}} | {{f:buyer_windows|,d}} | {{f:ndcg/raw|.6f}} | {{f:ndcg/qwen|.6f}} | **{{f:contrasts/qwen_vs_raw/delta|+.6f}}** {{f:contrasts/qwen_vs_raw/ci95|interval}} |

**Unit and uncertainty.** At each cutoff we include all customers with prior purchases, score binary nDCG@10 against eligible purchases and assign zero to an empty target. We average customers within a date, then give each date equal weight. The intervals use 4,000 paired bootstrap draws, keeping each customer’s observations together. The first interval is 97.5% because the first study specified two primary comparisons. The follow-up interval is 95%. The first study recorded {{a:contrasts/generated_card/wins_user_windows|,d}} improved and {{a:contrasts/generated_card/losses_user_windows|,d}} worsened customer-windows.

**Timing.** First cutoffs were November 2021 and February, May, August, October and November 2022. The follow-up used May, July and August 2021 and January, April and July 2022. All cutoffs fall on the first day of the month. The twelve 30-day target periods are disjoint. Customers can recur. We specified the follow-up controls after inspecting first-study examples and before computing their scores.

<div class="break"></div>

## 3. What the generated text contributes

The model sometimes returns the original JSON verbatim. To distinguish the words it produces from the choice of which cards to rewrite, we applied a literal field template to exactly the cards Qwen changed. We also shuffled its changed answers within each asset category, retaining echoes and the corpus of generated texts. Each row uses the same follow-up customers, first view and ranker.

| Second view of the card | All-customer nDCG@10 | What changes |
|---|---:|---|
| Original card | {{f:ndcg/raw|.6f}} | Duplicate the original six fields |
| Literal template on Qwen-edited cards | {{f:ndcg/mask_template|.6f}} | Preserve the model’s edit decisions |
| **Qwen paraphrase** | **{{f:ndcg/qwen|.6f}}** | Use the actual cached answer |
| Permuted Qwen text | {{f:ndcg/shuffled|.6f}} | Reassign changed answers within category |
| Unique ISIN vector | {{f:ndcg/identity|.6f}} | Give each asset an exact self-match |

Qwen improved on the matched template by **{{f:contrasts/qwen_vs_mask_template/delta|+.6f}}**, paired 95% interval {{f:contrasts/qwen_vs_mask_template/ci95|interval}}. Against the within-category shuffle the difference was {{f:contrasts/qwen_vs_category_shuffle/delta|+.6f}}, interval {{f:contrasts/qwen_vs_category_shuffle/ci95|interval}}. These runs support a gain over the literal template. They leave open how much overall accuracy requires each generated description to match its asset.

**Repeat versus new purchases.** We split each ranking’s discounted gain into previously bought and new assets, using the same full-target ideal DCG for both terms. Of the {{f:contrasts/qwen_vs_raw/delta|+.6f}} gain over raw cards, **{{cr:repeat_qwen_vs_raw/delta|+.6f}}** came from repeat assets and **{{cr:new_qwen_vs_raw/delta|+.6f}}** from new ones. The 95% interval for the new-asset contribution was {{cr:new_qwen_vs_raw/ci95|interval}}. The identity-vector control above illustrates how exact matching can reward repeats. We added this diagnostic after inspecting the first follow-up window.

### A purchase that fell out of the top ten

In November 2022 a customer bought TERNA ENERGY S.A. (CR), ISIN GRS496003005. The original card lists **XATH** as the market, **Utilities** as the sector and **Utilities - Renewable** as the industry. Qwen returned the following cached answer.

> {{examples:worsens/purchased/cached_response}}

The purchased stock moved from **rank {{examples:worsens/rankings/raw/target_rank}} to {{examples:worsens/rankings/para/target_rank}}**. The description confuses sector and market. The rank change also reflects changes to other cards and corpus term weights. In another customer’s list, the TERNA ENERGY FINANCE bond moved from {{examples:improves/rankings/raw/target_rank}} to {{examples:improves/rankings/para/target_rank}} even though Qwen copied both its card and the customer’s sole historical card. These examples can be inspected by ISIN in the exported rankings.

**Scope.** On the first six dates Latest Buy scored {{a:ndcg/latest_buy|.6f}} and Latest Buy with mE5 fill scored {{a:ndcg/e5_prior|.6f}}. Adding paraphrase-based reranking to the latter’s top 20 fill candidates changed nDCG by {{a:contrasts/strong_shortlist_vs_intact/delta|+.6f}}, 95% interval {{a:contrasts/strong_shortlist_vs_intact/ci95|interval}}. The practical gain depends on the base system. All observations come from one institution and measure customer choices.

<div class="break"></div>

## 4. The GSB team method and its FKN example run

For the prediction file we use **lr_prefix_e5_fill**. A logistic regression ranks a customer’s past assets by repeat-purchase likelihood using recency, frequency, sales, popularity and category. The remaining positions are filled using frozen multilingual-e5-base card vectors, a buy-count-weighted customer profile and a popularity prior of {{off:settings/e5_lambda|g}} × log(1 + earlier buyers). Regression training labels end by July 2020. The fill weight was selected on development labels ending before April 2021. The configuration was fixed before FKN evaluation.

**Evaluation cohort.** All results in the table are for the FKN example package. An official GSB score would require a run on the GSB evaluation cohort. The FKN cutoff is {{off:protocol/cutoff}}, with a {{off:protocol/horizon_days}}-day target for {{ev:metrics/users}} customers, including {{ev:metrics/empty_truth_users}} with no eligible purchase. The first seven rows are course references. The last three use the FKN evaluator. Our two card methods share the same rounding and tie rule.

{{table:official}}

For the card pair the FKN difference was {{main:package/contrasts/generated_card/delta|+.6f}}, 97.5% interval {{main:package/contrasts/generated_card/ci97.5|interval}}. Its direction agrees with the 30-day evaluation but the interval includes zero. For the team method, replacing mE5 fill with popularity cost {{off:paired_vs/lr_prefix_e5_fill-lr_pop/mean_diff|.6f}}. Separately, the package evaluator verified the exact team CSV at **{{ev:metrics/ndcg_at_10|.10f}}**.

### A separate result for the complete list

Starchenko’s branch fine-tunes Qwen3-8B to score whether a customer will repurchase a given asset. The regression gains two features, the logit of “Yes” and its rank within that customer’s past assets. On six earlier test dates, retaining identical tuned mE5 fill, all-customer nDCG moved from **{{mark:methods/lr_tune_e5ft/macro_all_warm|.6f}} to {{mark:methods/lr_tune_llm8_e5ft/macro_all_warm|.6f}}** ({{derived:mark_delta|+.6f}}). Across the {{dev:labelled_user_windows|,d}} windows with purchases, the paired difference was {{mark:paired_labelled/lr_tune_llm8_e5ft-lr_tune_e5ft/mean_diff|+.6f}}, 95% interval {{mark:paired_labelled/lr_tune_llm8_e5ft-lr_tune_e5ft/ci95|interval}}.

The branch supplies the training code and aggregate metrics. The 8B prompt contains asset names and recent dates beyond the regression’s summary features. An independent replay requires saved pair scores and tuned mE5 vectors or their regeneration. In a separate test, adding generic Qwen3-32B descriptions to raw card words changed repeat-ranking nDCG by {{b:contrasts/description_vs_raw/delta|+.6f}} on the first six dates.

**Deployment recommendation.** Keep the repeat-purchase regression and mE5 fill for the current system. Qwen paraphrases improved TF-IDF, but the gain did not carry over to reranking the top 20 mE5 candidates. The 8B repeat-purchase score warrants a pilot. First compare the same ranker with and without that score on fresh dates, holding the fill fixed. If the gain replicates, measure its value and inference cost in a controlled rollout.

<div class="break"></div>

## 5. Contribution and reproducibility

| Member | Contribution | Evidence in the repository |
|---|---|---|
| Aleksei Kosychev | Generated card paraphrases and embeddings on Kaggle, evaluated them across dates and integrated the mE5 fill into the team ranker | Kaggle embeddings [62e0fdb](https://github.com/ak1232320/rec-sys-hw1/commit/62e0fdb1f1bd1121f0b7bc642ee950b77dc8df26) · Paraphrases and temporal tests [2b711ad](https://github.com/ak1232320/rec-sys-hw1/commit/2b711ad75cd26ebe496418780f9d21921d04d2a2) · FKN encoder evaluation [95ce0d8](https://github.com/ak1232320/rec-sys-hw1/commit/95ce0d8b0ce5793c20c13cca92d325ceaf44595c) · Team ranker integration [6dddb07](https://github.com/ak1232320/rec-sys-hw1/commit/6dddb07c1b5ad6fc9a433b78cb34e3710615e034) |
| Mark Starchenko | Built the repeat-purchase regression, tested sensitivity to candidate order and evaluated a fine-tuned Qwen3-8B ranker | Regression baseline [bb64f11](https://github.com/ak1232320/rec-sys-hw1/commit/bb64f110d29193a382f1232d5128617a4a1de948) · Order-permutation test [dce0640](https://github.com/ak1232320/rec-sys-hw1/commit/dce0640e8c7f62cdb92f191deca0ac20f9ea48f1) · LLM score features [ff03175](https://github.com/ak1232320/rec-sys-hw1/commit/ff03175b9b35a3f731c0e5ae5c0b9ab2c3f5fad3) · 8B full-list evaluation [8be3b48](https://github.com/ak1232320/rec-sys-hw1/commit/8be3b4800d94459e22264b018744dcd17dffdae0) |
| Konstantin Patrushev | Reranked fixed shortlists, tested the effect of customer history and traced ranking errors across runs | Shortlist protocol and pilot [4bf8d34](https://github.com/ak1232320/rec-sys-hw1/commit/4bf8d34de075d0180d46f0c12f2093660a1a24c2) · Cross-hardware check [c7ba3be](https://github.com/ak1232320/rec-sys-hw1/commit/c7ba3be2704f702cecf39c6278459ddda5b36800) · Manual rank check [d444c07](https://github.com/ak1232320/rec-sys-hw1/commit/d444c07e4aff3b4e82f13e3dc423bfe1ee2a1d80) · FKN hybrid evaluation [76afef5](https://github.com/ak1232320/rec-sys-hw1/commit/76afef509b3d4a5bcd1cf1e126b9dddbfb46b641) |

**Research runs.** {{gen:model}} used greedy decoding, revision <code>{{gen:revision}}</code>, with {{gen:prompts}} cached prompts. Missing, empty or overlong answers (over 40 words) fall back to the original card. Across the first six dates the invalid count was zero. The last two dates had one and four missing cards respectively. Protocols and hashes are in <code>final-project/llm-fill-study</code>. Run from the repository root:

~~~
python -B final-project/llm-fill-study/run.py
python -B final-project/llm-fill-study/card_controls.py
python -B final-project/llm-fill-study/examples.py
python -B final-project/llm-fill-study/branch_prefix.py
~~~

**Reproducing the FKN example.** Pipeline commit <code>6dddb07c1b5ad6fc9a433b78cb34e3710615e034</code>. Supply the four FAR-Trans source CSVs and FKN package, Python 3.12 and NumPy. The pipeline verifies source and user checksums and scores the ten recommendations per customer.

~~~
python final-project/submission/src/team_pipeline.py --package FAR_Trans_FKN_Final/FAR_Trans_FKN_Final
~~~

The checked file is <code>final-project/submission/outputs/FAR_Trans_FKN_Final/predictions.csv</code>. Its SHA-256 is <code>{{ev:predictions_sha256}}</code>. The saved run measured {{off:timing_seconds/training_lr_once_incl_data_load|.1f}} s to train the regression and {{off:timing_seconds/end_to_end_generation_all_arms_500_users|.1f}} s end to end for all five benchmark arms together on CPU. Cached mE5 vectors were computed once. Customers without a usable history vector use a popularity fill ({{off:fallbacks/empty_profile_popularity_fill/lr_prefix_e5_fill}} on FKN).

**AI assistance and checks.** The team used coding assistants for implementation and drafting. Codex assisted the follow-up analyses and this revision. The course evaluator verified the single-method CSV. Documented human checks include Kosychev’s per-customer nDCG calculation and Patrushev’s trace of a purchase moving from shortlist position 11 to rank 2.

### References and code

1. J. Sanz-Cruzado, N. Droukas and R. McCreadie. *FAR-Trans: An Investment Dataset for Financial Asset Recommendation* (2024). [Paper](https://arxiv.org/abs/2407.08692) · [Dataset](https://researchdata.gla.ac.uk/1658/)
2. H. Lyu et al. *LLM-Rec: Personalized Recommendation via Prompting Large Language Models* (2024). [Paper](https://arxiv.org/abs/2307.15780)
3. S. Jin. *RecSys-LLMs*. [GSB/AVITO project brief](https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/project_GSB_AVITO.md) · [Team repository](https://github.com/ak1232320/rec-sys-hw1) · [Pinned 8B experiment](https://github.com/ak1232320/rec-sys-hw1/tree/8be3b4800d94459e22264b018744dcd17dffdae0/final-project/starchenko)
