# Does a Qwen paraphrase of an asset card help a TF-IDF recommender?

<div class="byline"><strong>GSB · LLM4Rec Final Project · Encoder track</strong><br>Team 4 (“name”) · Aleksei Kosychev, Konstantin Patrushev and Mark Starchenko</div>

**Abstract.** We add a Qwen3-1.7B paraphrase to each asset card of a fixed TF-IDF recommender and change nothing else. On the official GSB list (433 customers) our paraphrases raise nDCG@10 from {{g:our_card_arms/card_original/ndcg_at_10|.6f}} to **{{g:our_card_arms/card_qwen/ndcg_at_10|.6f}}**, difference {{g:contrasts/our_qwen_vs_original/total/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_original/total/ci95|ci4}}. The course’s own run of the same Encoder gains {{g:contrasts/course_qwen_vs_original/total/mean_diff|+.4f}}, and its interval includes zero. The gain comes from assets the customer had already bought. Paraphrases handed to the wrong asset of the same category score even higher, so we found no sign that the meaning of the text helps. The submitted file comes from a learned ranker that uses no generated text: **{{e:metrics/ndcg_at_10|.6f}}** against {{g:course_references/latest_buy/ndcg_at_10|.6f}} for Latest Buy.

## 1. One change in a fixed recommender

The task is to rank ten assets that a customer of a Greek bank will buy next, using only data from before the prediction date [1, 3]. LLM-Rec [2] enriches item text with a language model. The course Encoder applies this idea to asset cards: name, category, subcategory, sector, industry and market. We ask whether the added text improves the ranking, and through which purchases.

**Control.** The original card is encoded twice with TF-IDF. **Treatment.** The second copy is replaced by Qwen’s rendering of the same six fields. Everything else is identical. Each view has its own vocabulary, is L2-normalised and gets half the weight. The customer profile weights past assets by the number of buys. All 785 eligible assets, including past purchases, are ranked by cosine similarity, with ties broken by ISIN. In our run Qwen changed {{derived:cards_changed}} cards and copied the other {{derived:cards_copied}} word for word. No answer was missing, empty or over the 40-word limit, so the fallback to the original card was never used.

## 2. The answer on the official GSB list

Cutoff 1 September 2021, 60-day window, 433 customers. The package evaluator scored every row. The claim rests on pairs **A** and **B**. The repeat part is the portion of nDCG@10 earned by assets the customer had bought before. Intervals are 95%, paired by customer, 10,000 bootstrap draws.

{{table:cards}}

**Does it help?** In B the paraphrase helps {{g:contrasts/our_qwen_vs_original/total/better}} customers and hurts {{g:contrasts/our_qwen_vs_original/total/worse}}. It also beats a literal “Field: value” template on exactly the cards Qwen changed, by {{g:contrasts/our_qwen_vs_template/total/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_template/total/ci95|ci4}}. In A, with the same model revision and prompt, the gain is a third as large and may be zero. The two controls are equal, so the difference lies in the generated text. The package does not ship that text, and we have not isolated the reason. One candidate is number precision: the course runtime uses bfloat16 on a GPU, as in our run, and float32 on a CPU. One generation run is weak evidence for a method of this kind.

**Through which purchases?** In B the repeat part grows by {{g:contrasts/our_qwen_vs_original/repeat_part/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_original/repeat_part/ci95|ci4}}. The part earned by new assets changes by {{g:contrasts/our_qwen_vs_original/new_part/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_original/new_part/ci95|ci4}}. Two controls speak against meaning as the cause. Paraphrases shuffled within each category beat the correct assignment by {{derived:permuted_gain|.4f}} {{derived:permuted_ci|ci4}}. A second view that holds only the asset’s own ISIN reaches {{g:our_card_arms/card_isin_identity/ndcg_at_10|.6f}}. Our explanation is that both make a card less similar to its neighbours, so the customer’s own past assets move up.

## 3. Does it hold on other dates?

Before the package was released we ran pair B on twelve other monthly cutoffs with a 30-day window and every customer who had bought something before. Customers who buy nothing in the window score zero, so the values are lower than in section 2. None of these windows overlaps the official one.

| Cutoffs | Customer-windows | Original card | Original + Qwen | Paired difference (interval) |
|---|---:|---:|---:|---|
| Six dates, Nov 2021 – Nov 2022 | {{a:user_windows|,d}} | {{a:ndcg/full_raw|.6f}} | {{a:ndcg/full_para|.6f}} | {{a:contrasts/generated_card/delta|+.6f}} {{a:contrasts/generated_card/ci97.5|interval}} |
| Six follow-up dates, May 2021 – Jul 2022 | {{f:user_windows|,d}} | {{f:ndcg/raw|.6f}} | {{f:ndcg/qwen|.6f}} | {{f:contrasts/qwen_vs_raw/delta|+.6f}} {{f:contrasts/qwen_vs_raw/ci95|interval}} |

The paraphrase wins on all {{derived:dates_better}} dates. The first interval is 97.5% because that study had two primary comparisons. The pattern behind the gain repeats as well: in the follow-up, past assets bring {{derived:repeat_share|.0%}} of it, shuffled text scores {{f:ndcg/shuffled|.6f}} and the ISIN view {{f:ndcg/identity|.6f}}.

**One purchase that the paraphrase lost.** In November 2022 a customer bought TERNA ENERGY S.A. (CR), ISIN GRS496003005. Its card says market **XATH**, sector **Utilities**, industry **Utilities - Renewable**. Qwen wrote:

> {{examples:worsens/purchased/cached_response}}

It dropped the exchange code, called the industry a sector and called the sector a market. The stock moved from rank {{examples:worsens/rankings/raw/target_rank}} to {{examples:worsens/rankings/para/target_rank}}, out of the top ten. Other cards and the term weights changed too, so this sentence is not the only cause.

## 4. The submitted ranking

**Method.** The benchmark file holds one method, `{{e:method}}`. A LightGBM model scores the assets a customer bought before plus the assets popular at the cutoff, {{r:candidates_per_user_mean|.0f}} per customer on average, and returns the ten best. It joins two earlier parts of the team’s work: Starchenko’s regression on past purchases and Kosychev’s mE5 similarity for new assets. The features describe the customer’s own trades in the asset, recent purchases by other customers, co-purchases, prices before the cutoff, mE5 card similarity and the customer profile. No generated text is used.

**How it was chosen.** We applied the package’s customer rule to earlier months: a buy in the last three months and at least three assets bought in the next 60 days. For 1 September 2021 the same code returns exactly the 433 official customers. Each of seven validation months (January – July 2021) was predicted by models trained only on months whose label window had already closed. All labels end on 29 August 2021. The candidates and the decision rule were committed ([b737d35](https://github.com/ak1232320/rec-sys-hw1/commit/b737d35)) before any ranker of ours was scored on the official list. On validation Latest Buy scores {{s:ndcg_at_10/latest_buy|.4f}}, our method of 9 December (regression + mE5 fill) {{s:ndcg_at_10/lr_prefix_e5_fill|.4f}}, and the new ranker {{s:ndcg_at_10/rank|.4f}} with a LambdaRank loss, {{s:ndcg_at_10/blend|.4f}} with both losses and **{{s:ndcg_at_10/binary|.4f}}** with cross-entropy, which we submitted. It beats the December method by {{derived:gate|.4f}} {{derived:gate_ci|ci4}} and in all {{derived:gate_months}} months. A few other settings were tried on the same months (listed in the protocol), so validation scores are slightly optimistic.

{{table:official}}

On the official list the ranker improves on Latest Buy for {{o:contrasts/team4_ranker-latest_buy/total/better}} customers and loses for {{o:contrasts/team4_ranker-latest_buy/total/worse}}. A better order of past assets brings {{o:contrasts/team4_ranker-latest_buy/repeat_part/mean_diff|+.4f}} and assets new to the customer bring {{o:contrasts/team4_ranker-latest_buy/new_part/mean_diff|+.4f}}.

**What does the paraphrase add to a strong ranker?** We added or removed groups of features and retrained on the validation months. These runs use the LambdaRank loss and did not affect the choice.

{{table:ablation}}

The customer’s own trades matter most, then the behaviour of other customers. Card text in any form adds nothing we can measure, and the paraphrase is no exception. Our reading is that the ranker already gets from purchase dates and counts what the paraphrase gave the text-only recommender.

**Two other uses of an LLM.** Starchenko fine-tuned Qwen3-8B to answer “will the customer buy this asset again?” and gave the probability of “Yes” to his regression. On six 30-day test dates this added {{mark:paired_labelled/lr_tune_llm8_e5ft-lr_tune_e5ft/mean_diff|+.4f}} {{mark:paired_labelled/lr_tune_llm8_e5ft-lr_tune_e5ft/ci95|ci4}} over the same regression, on {{dev:labelled_user_windows|,d}} customer-windows with a purchase. One of those windows starts on 1 September 2021, so this is a homework result and not an independent test for the official list. Patrushev let Qwen3-1.7B choose assets for the free slots from 20 fixed candidates. On the FKN example package, showing it the customer’s history instead of hiding it changed nDCG by {{kp:paired_vs/R_llm-R_llm_blind/mean_diff|+.4f}} {{kp:paired_vs/R_llm-R_llm_blind/ci95|ci4}}.

**Conclusion.** Paraphrased cards can lift a recommender that sees only text, mostly through assets the customer already bought, and the size of the lift differs between generation runs. We would not add them to a system that uses purchase history. The LLM signal we would test next is the fine-tuned purchase score, inside this ranker and on the same seven months.

<div class="break"></div>

## 5. Contributions and reproducibility

| Member | Contribution | Evidence in the repository |
|---|---|---|
| Aleksei Kosychev | Card paraphrases and embeddings on Kaggle, tests across dates and on the official list, mE5 fill, submitted ranker | [62e0fdb](https://github.com/ak1232320/rec-sys-hw1/commit/62e0fdb1f1bd1121f0b7bc642ee950b77dc8df26), [2b711ad](https://github.com/ak1232320/rec-sys-hw1/commit/2b711ad75cd26ebe496418780f9d21921d04d2a2), [6dddb07](https://github.com/ak1232320/rec-sys-hw1/commit/6dddb07c1b5ad6fc9a433b78cb34e3710615e034), [b737d35](https://github.com/ak1232320/rec-sys-hw1/commit/b737d35) |
| Mark Starchenko | Repeat-purchase regression, test of candidate order, fine-tuned Qwen3-8B score and text encoders | [bb64f11](https://github.com/ak1232320/rec-sys-hw1/commit/bb64f110d29193a382f1232d5128617a4a1de948), [dce0640](https://github.com/ak1232320/rec-sys-hw1/commit/dce0640e8c7f62cdb92f191deca0ac20f9ea48f1), [8be3b48](https://github.com/ak1232320/rec-sys-hw1/commit/8be3b4800d94459e22264b018744dcd17dffdae0) |
| Konstantin Patrushev | Qwen3-1.7B reranking of fixed shortlists, test of customer history, error tracing across runs | [4bf8d34](https://github.com/ak1232320/rec-sys-hw1/commit/4bf8d34de075d0180d46f0c12f2093660a1a24c2), [d444c07](https://github.com/ak1232320/rec-sys-hw1/commit/d444c07e4aff3b4e82f13e3dc423bfe1ee2a1d80), [76afef5](https://github.com/ak1232320/rec-sys-hw1/commit/76afef509b3d4a5bcd1cf1e126b9dddbfb46b641) |

**From score to file.** All paths are in <code>final-project/gsb</code>, and each script takes <code>--package FAR_Trans_GSB_Final_433_v2</code> except <code>ranker.py select</code>. The README lists the full commands.

| Result | Command | Predictions | Scores |
|---|---|---|---|
| Section 2 | <code>src/card_pair.py</code> | <code>outputs/predictions_card_arms.csv</code> | <code>outputs/card_pair.json</code> |
| Section 4, validation | <code>src/ranker.py select</code> | <code>outputs/selection_per_customer.csv</code> | <code>outputs/selection.json</code> |
| **Submitted file** | <code>src/ranker.py predict</code>, <code>src/evaluate.py</code> | **<code>outputs/predictions.csv</code>** | <code>outputs/evaluator_output.json</code> |

SHA-256 of the submitted CSV: <code>{{e:predictions_sha256}}</code>. On a laptop CPU, training takes {{t:seconds/training_once|.0f}} s once and the recommendations for all 433 customers take {{t:seconds/recommendation_generation|.1f}} s, including data loading. No language model runs at prediction time, and the mE5 vectors were computed once. All 433 customers had past purchases, so no fallback list was needed. The twelve-date study with its protocols is in <code>final-project/llm-fill-study</code>.

**Limits.** The data come from one bank and show what customers bought, not how well it performed. The customer list itself is chosen by future activity. Our homework used a 30-day window from 1 September 2021 as one of six test dates, and the FKN example package covers the same 60 days for other customers. General knowledge such as “mE5 fill helps” is therefore not fully blind to the official period. Qwen3 and its training data are newer than 2021, although the card prompts contain no dates or prices. All fitted weights and the choice of the submitted method use earlier labels only.

**AI assistance and checks.** The team used coding assistants (Claude Code, Codex) for implementation, analysis and drafting. Automated tests confirm that features do not change when all later data are deleted. Documented human checks include Kosychev’s per-customer nDCG calculation and Patrushev’s trace of a purchase moving from shortlist position 11 to rank 2.

### References

1. J. Sanz-Cruzado, N. Droukas and R. McCreadie. *FAR-Trans: An Investment Dataset for Financial Asset Recommendation* (2024). [Paper](https://arxiv.org/abs/2407.08692) · [Dataset](https://researchdata.gla.ac.uk/1658/)
2. H. Lyu et al. *LLM-Rec: Personalized Recommendation via Prompting Large Language Models* (2024). [Paper](https://arxiv.org/abs/2307.15780)
3. S. Jin. *RecSys-LLMs*. [GSB project brief](https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/project_GSB_AVITO.md) · [Team repository](https://github.com/ak1232320/rec-sys-hw1)
