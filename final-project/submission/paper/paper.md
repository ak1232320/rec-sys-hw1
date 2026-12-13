# Does a Qwen paraphrase of an asset card help a TF-IDF recommender?

<div class="byline"><strong>GSB · LLM4Rec Final Project · Encoder track</strong><br>Team 4 (“name”) · Aleksei Kosychev, Konstantin Patrushev and Mark Starchenko</div>

**Abstract.** We add a Qwen3-1.7B paraphrase to each asset card of a fixed TF-IDF recommender and change nothing else. On the official GSB list (433 customers) the answer depends on the generation run. Eight runs of the same model and prompt change nDCG@10 by {{gr:summary/official/min|+.4f}} to {{gr:summary/official/max|+.4f}}, median {{gr:summary/official/median|+.4f}}, from a control score of {{g:our_card_arms/card_original/ndcg_at_10|.4f}}, and {{derived:runs_clear}} of the eight intervals lie above zero. The course’s own run gains {{g:contrasts/course_qwen_vs_original/total/mean_diff|+.4f}}, with an interval that includes zero. In our first run, which we analysed in detail, the gain comes from assets the customer had already bought, and paraphrases handed to the wrong asset of the same category do even better. We conclude that the benefit is small and unreliable, and we found no sign that the meaning of the text helps. As the course asks, the submitted file is LLM-based: our learned ranker with the paraphrase added, chosen on earlier months. It scores **{{le:metrics/ndcg_at_10|.6f}}**, against {{lo:methods/team4_ranker/ndcg_at_10|.6f}} for the same ranker without generated text (our non-LLM baseline; the difference includes zero) and {{g:course_references/latest_buy/ndcg_at_10|.6f}} for Latest Buy.

## 1. One change in a fixed recommender

The task is to rank ten assets that a customer of a Greek bank will buy next, using only data from before the prediction date [1, 3]. LLM-Rec [2] enriches item text with a language model. The course Encoder applies this idea to asset cards: name, category, subcategory, sector, industry and market. We ask whether the added text improves the ranking, and through which purchases.

**Control.** The original card is encoded twice with TF-IDF. **Treatment.** The second copy is replaced by Qwen’s rendering of the same six fields. Everything else is identical. Each view has its own vocabulary, is L2-normalised and gets half the weight. The customer profile weights past assets by the number of buys. All 785 eligible assets, including past purchases, are ranked by cosine similarity, with ties broken by ISIN. In our run Qwen changed {{derived:cards_changed}} cards and copied the other {{derived:cards_copied}} word for word. No answer was missing, empty or over the 40-word limit, so the fallback to the original card was never used.

## 2. The answer on the official GSB list

Cutoff 1 September 2021, 60-day window, 433 customers. The package evaluator scored every row. The claim rests on pairs **A** and **B**. The repeat part is the portion of nDCG@10 earned by assets the customer had bought before. Intervals are 95%, paired by customer, 10,000 bootstrap draws.

{{table:cards}}

**Does it help?** Pair B uses the text we generated for homework 3, before the package existed. Here the paraphrase helps {{g:contrasts/our_qwen_vs_original/total/better}} customers and hurts {{g:contrasts/our_qwen_vs_original/total/worse}}. It also beats a literal “Field: value” template on exactly the cards Qwen changed, by {{g:contrasts/our_qwen_vs_template/total/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_template/total/ci95|ci4}}. In A, with the same model revision and prompt, the gain is a third as large and may be zero. The two controls are equal, so the difference lies in the generated text. We therefore generated the paraphrases seven more times.

**Through which purchases?** In B the repeat part grows by {{g:contrasts/our_qwen_vs_original/repeat_part/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_original/repeat_part/ci95|ci4}}. The part earned by new assets changes by {{g:contrasts/our_qwen_vs_original/new_part/mean_diff|+.4f}} {{g:contrasts/our_qwen_vs_original/new_part/ci95|ci4}}. Two controls speak against meaning as the cause. Paraphrases shuffled within each category beat the correct assignment by {{derived:permuted_gain|.4f}} {{derived:permuted_ci|ci4}}. A second view that holds only the asset’s own ISIN reaches {{g:our_card_arms/card_isin_identity/ndcg_at_10|.6f}}. Our explanation is that both make a card less similar to its neighbours, so the customer’s own past assets move up.

## 3. Is the gain stable?

**Across generation runs.** We fixed the rule first ([379a16f](https://github.com/ak1232320/rec-sys-hw1/commit/379a16f)): report every run, and claim that a paraphrase helps only if all eight gains are positive on both customer sets. Model revision and prompts are the same in all runs.

{{table:runs}}

The rule is not met. On the official list {{gr:summary/official/positive}} of 8 gains are positive and {{derived:runs_clear}} intervals exclude zero. On the validation months of section 4 all {{gr:summary/validation/positive}} are positive, with a median of {{gr:summary/validation/median|+.4f}}. The text behind pair B, greedy decoding in bfloat16, is the best of the eight on both sets. Greedy decoding in float32 or float16 gives about {{gr:runs/greedy_float32/official/mean_diff|+.4f}}, close to the course’s {{g:contrasts/course_qwen_vs_original/total/mean_diff|+.4f}}. So a change of number format alone cuts the gain by more than half, and pair B by itself would have overstated the effect.

**Across dates.** Before the package was released we ran pair B on twelve other monthly cutoffs with a 30-day window and every customer who had bought something before. Customers who buy nothing in the window score zero, so the values are lower than in section 2. None of these windows overlaps the official one.

| Cutoffs | Customer-windows | Original card | Original + Qwen | Paired difference (interval) |
|---|---:|---:|---:|---|
| Six dates, Nov 2021 – Nov 2022 | {{a:user_windows|,d}} | {{a:ndcg/full_raw|.6f}} | {{a:ndcg/full_para|.6f}} | {{a:contrasts/generated_card/delta|+.6f}} {{a:contrasts/generated_card/ci97.5|interval}} |
| Six follow-up dates, May 2021 – Jul 2022 | {{f:user_windows|,d}} | {{f:ndcg/raw|.6f}} | {{f:ndcg/qwen|.6f}} | {{f:contrasts/qwen_vs_raw/delta|+.6f}} {{f:contrasts/qwen_vs_raw/ci95|interval}} |

The paraphrase wins on all {{derived:dates_better}} dates. These runs use the same bfloat16 text as pair B, so they show stability over time and not over generations. The first interval is 97.5% because that study had two primary comparisons. The pattern behind the gain repeats as well: in the follow-up, past assets bring {{derived:repeat_share|.0%}} of it, shuffled text scores {{f:ndcg/shuffled|.6f}} and the ISIN view {{f:ndcg/identity|.6f}}.

**One purchase that the paraphrase lost.** In November 2022 a customer bought TERNA ENERGY S.A. (CR), ISIN GRS496003005. Its card says market **XATH**, sector **Utilities**, industry **Utilities - Renewable**. Qwen wrote:

> {{examples:worsens/purchased/cached_response}}

It dropped the exchange code, called the industry a sector and called the sector a market. The stock moved from rank {{examples:worsens/rankings/raw/target_rank}} to {{examples:worsens/rankings/para/target_rank}}, out of the top ten. Other cards and the term weights changed too, so this sentence is not the only cause.

## 4. The submitted ranking

**Why the file is LLM-based.** The course treats the use of an LLM as a design constraint: submit the LLM-based variant that did best on development data and compare it under the same conditions with the strongest non-LLM method.

**The non-LLM baseline.** `team4_ranker` is a LightGBM model that scores the assets a customer bought before plus the assets popular at the cutoff, {{r:candidates_per_user_mean|.0f}} per customer on average, and returns the ten best. It joins two earlier parts of the team’s work: Starchenko’s regression on past purchases and Kosychev’s mE5 similarity for new assets. The features describe the customer’s own trades in the asset, recent purchases by other customers, co-purchases, prices before the cutoff, mE5 card similarity and the customer profile. It uses no generated text.

**Development months.** We applied the package’s customer rule to earlier months: a buy in the last three months and at least three assets bought in the next 60 days. For 1 September 2021 the same code returns exactly the 433 official customers. Each of seven validation months (January – July 2021) was predicted by models trained only on months whose label window had already closed. All labels end on 29 August 2021. The candidates and the decision rule for the baseline were committed ([b737d35](https://github.com/ak1232320/rec-sys-hw1/commit/b737d35)) before any ranker of ours was scored on the official list. On validation Latest Buy scores {{s:ndcg_at_10/latest_buy|.4f}}, our method of 9 December (regression + mE5 fill) {{s:ndcg_at_10/lr_prefix_e5_fill|.4f}}, and the ranker {{s:ndcg_at_10/rank|.4f}} with a LambdaRank loss, {{s:ndcg_at_10/blend|.4f}} with both losses and **{{s:ndcg_at_10/binary|.4f}}** with cross-entropy, the best of the three. It beats the December method by {{derived:gate|.4f}} {{derived:gate_ci|ci4}} and in all {{derived:gate_months}} months. A few other settings were tried on the same months (listed in the protocol), so validation scores are slightly optimistic.

**The LLM-based file.** To the same feature table we add the TF-IDF similarity of each card to the customer’s purchases in two versions: the original six fields and the cached Qwen3-1.7B paraphrase of pair B, each weighted by purchase counts and by recent purchases. The paraphrase, computed once per card, is the only LLM input. The matched control keeps the original-card similarity and drops only the paraphrase. Three losses were the candidates, and the rule was to submit the one with the highest validation score even if it did not beat the non-LLM ranker. Both were committed ([b765008](https://github.com/ak1232320/rec-sys-hw1/commit/b765008)) after the non-LLM ranker had been scored on the official list, but before any LLM-based ranker was.

{{table:llm}}

Cross-entropy with the paraphrase scored best and is the submitted file, `{{le:method}}`. On validation it is {{ls:contrasts/binary_qwen-team4_ranker/mean_diff|+.4f}} {{ls:contrasts/binary_qwen-team4_ranker/ci95|ci4}} against the non-LLM ranker. For no loss does the paraphrase move the score beyond noise.

{{table:official}}

On the official list the submitted file is {{lo:contrasts/team4_ranker_qwen-team4_ranker/total/mean_diff|+.4f}} {{lo:contrasts/team4_ranker_qwen-team4_ranker/total/ci95|ci4}} against the non-LLM ranker ({{lo:contrasts/team4_ranker_qwen-team4_ranker/total/better}} customers better, {{lo:contrasts/team4_ranker_qwen-team4_ranker/total/worse}} worse) and {{lo:contrasts/team4_ranker_qwen-team4_ranker_original_card/total/mean_diff|+.4f}} {{lo:contrasts/team4_ranker_qwen-team4_ranker_original_card/total/ci95|ci4}} against its matched control. Both intervals include zero, so the paraphrase does not improve the ranker on this list either. Against Latest Buy the file gains {{lo:contrasts/team4_ranker_qwen-latest_buy/total/mean_diff|+.4f}}: a better order of past assets brings {{lo:contrasts/team4_ranker_qwen-latest_buy/repeat_part/mean_diff|+.4f}} and assets new to the customer {{lo:contrasts/team4_ranker_qwen-latest_buy/new_part/mean_diff|+.4f}}. That gain comes from the ranker, not from the LLM.

**What does the paraphrase add to a strong ranker?** We also added or removed groups of features of the non-LLM ranker and retrained on the validation months. These runs use the LambdaRank loss and did not affect either choice.

{{table:ablation}}

The customer’s own trades matter most, then the behaviour of other customers. Card text in any form adds nothing we can measure, and the paraphrase is no exception. Our reading is that the ranker already gets from purchase dates and counts what the paraphrase gave the text-only recommender.

**Two other uses of an LLM.** Starchenko fine-tuned Qwen3-8B to answer “will the customer buy this asset again?” and gave the probability of “Yes” to his regression. On six 30-day test dates this added {{mark:paired_labelled/lr_tune_llm8_e5ft-lr_tune_e5ft/mean_diff|+.4f}} {{mark:paired_labelled/lr_tune_llm8_e5ft-lr_tune_e5ft/ci95|ci4}} over the same regression, on {{dev:labelled_user_windows|,d}} customer-windows with a purchase. One of those windows starts on 1 September 2021, so this is a homework result and not an independent test for the official list. Patrushev let Qwen3-1.7B choose assets for the free slots behind the Latest Buy prefix from 20 fixed candidates. On the official list ({{kp:users_with_free_slot}} customers have a free slot), showing the model the customer’s history instead of hiding it changed nDCG by {{kp:paired_vs/R_llm-R_llm_blind/mean_diff|+.4f}} {{kp:paired_vs/R_llm-R_llm_blind/ci95|ci4}}, and reordering the mE5 shortlist changed it by {{kp:paired_vs/R_e5-e5_blend/mean_diff|+.4f}} {{kp:paired_vs/R_e5-e5_blend/ci95|ci4}} against the shortlist’s own order.

**Conclusion.** Following the course’s design constraint, the benchmark file is LLM-based: our learned ranker with the Qwen paraphrase added. The paraphrase itself does not improve the ranker: on validation and on the official list the file is within noise of, and slightly below, the same ranker without generated text. In a recommender that sees only text the gain is small and changes with the generation run; where we traced it, it came from assets the customer already bought. These results cover this model, prompt and pipeline. They do not show that LLMs cannot help with this task. The LLM signal we would test next is the fine-tuned purchase score, inside this ranker and on the same seven months.

## 5. Contributions and reproducibility

| Member | Contribution | Evidence in the repository |
|---|---|---|
| Aleksei Kosychev | Card paraphrases and embeddings on Kaggle, tests across dates and on the official list, mE5 fill, the ranker behind both files | [62e0fdb](https://github.com/ak1232320/rec-sys-hw1/commit/62e0fdb1f1bd1121f0b7bc642ee950b77dc8df26), [2b711ad](https://github.com/ak1232320/rec-sys-hw1/commit/2b711ad75cd26ebe496418780f9d21921d04d2a2), [6dddb07](https://github.com/ak1232320/rec-sys-hw1/commit/6dddb07c1b5ad6fc9a433b78cb34e3710615e034), [b737d35](https://github.com/ak1232320/rec-sys-hw1/commit/b737d35) |
| Mark Starchenko | Repeat-purchase regression, test of candidate order, fine-tuned Qwen3-8B score and text encoders | [bb64f11](https://github.com/ak1232320/rec-sys-hw1/commit/bb64f110d29193a382f1232d5128617a4a1de948), [dce0640](https://github.com/ak1232320/rec-sys-hw1/commit/dce0640e8c7f62cdb92f191deca0ac20f9ea48f1), [8be3b48](https://github.com/ak1232320/rec-sys-hw1/commit/8be3b4800d94459e22264b018744dcd17dffdae0) |
| Konstantin Patrushev | Qwen3-1.7B reranking of fixed shortlists, test of customer history, error tracing across runs, LLM-based benchmark file | [4bf8d34](https://github.com/ak1232320/rec-sys-hw1/commit/4bf8d34de075d0180d46f0c12f2093660a1a24c2), [d444c07](https://github.com/ak1232320/rec-sys-hw1/commit/d444c07e4aff3b4e82f13e3dc423bfe1ee2a1d80), [76afef5](https://github.com/ak1232320/rec-sys-hw1/commit/76afef509b3d4a5bcd1cf1e126b9dddbfb46b641), [b765008](https://github.com/ak1232320/rec-sys-hw1/commit/b765008) |

**From score to file.** All paths are in <code>final-project/gsb</code>, and each script takes <code>--package FAR_Trans_GSB_Final_433_v2</code> except the two <code>select</code> steps; the README lists all commands.

| Result | Command | Predictions | Scores |
|---|---|---|---|
| Section 2 | <code>src/card_pair.py</code> | <code>outputs/predictions_card_arms.csv</code> | <code>outputs/card_pair.json</code> |
| Section 3, runs | <code>src/generation_runs.py</code> | <code>kaggle/output/</code> (texts) | <code>outputs/generation_runs.json</code> |
| Section 4, non-LLM baseline | <code>src/ranker.py select</code>, <code>predict</code>, <code>src/evaluate.py</code> | <code>outputs/predictions.csv</code> | <code>outputs/selection.json</code>, <code>outputs/official.json</code> |
| Section 4, LLM-based variants | <code>src/llm_select.py select</code> | — | <code>outputs/llm_selection.json</code> |
| **Submitted file** | <code>src/llm_select.py predict</code>, <code>evaluate</code>; <code>src/llm_timing.py</code> | **<code>outputs/predictions_llm.csv</code>** | <code>outputs/llm_evaluator_output.json</code>, <code>outputs/llm_official.json</code> |

SHA-256 of the submitted CSV: <code>{{le:predictions_sha256}}</code>. On a laptop CPU ({{lt:machine}}) the submitted file trains once in {{lt:seconds/training_once|.0f}} s and makes the lists for all 433 customers in {{lt:seconds/recommendation_generation|.1f}} s with data loading, {{lt:seconds/card_similarities_from_cached_paraphrases|.1f}} s of it for the card similarities; the non-LLM ranker took {{t:seconds/training_once|.0f}} s and {{t:seconds/recommendation_generation|.1f}} s on another laptop. No language model runs at prediction time: paraphrases and mE5 vectors were computed once per card. No fallback was needed: every customer had past purchases and {{lr:missing_paraphrases_official}} cards lacked a paraphrase. The twelve-date study is in <code>final-project/llm-fill-study</code>.

**Limits.** The data come from one bank and show what customers bought, not how well it performed. The customer list itself is chosen by future activity. Our homework used a 30-day window from 1 September 2021 as one of six test dates, and the FKN example package covers the same 60 days for other customers. General knowledge such as “mE5 fill helps” is therefore not fully blind to the official period. Qwen3 and its training data are newer than 2021, although the card prompts contain no dates or prices. All fitted weights and the choice of the submitted method use earlier labels only.

**AI assistance and checks.** The team used coding assistants (Claude Code, Codex) for implementation, analysis and drafting. Automated tests confirm that features do not change when all later data are deleted. Documented human checks include Kosychev’s per-customer nDCG calculation and Patrushev’s trace of a purchase moving from shortlist position 11 to rank 2. For the submitted file Patrushev recomputed one customer (`01767AE7…`) by hand from `transactions.csv`: two of the three assets bought in the window are at ranks 5 and 7, nDCG@10 = 0.3380.

### References

1. J. Sanz-Cruzado, N. Droukas and R. McCreadie. *FAR-Trans: An Investment Dataset for Financial Asset Recommendation* (2024). [Paper](https://arxiv.org/abs/2407.08692) · [Dataset](https://researchdata.gla.ac.uk/1658/)
2. H. Lyu et al. *LLM-Rec: Personalized Recommendation via Prompting Large Language Models* (2024). [Paper](https://arxiv.org/abs/2307.15780)
3. S. Jin. *RecSys-LLMs*. [GSB project brief](https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/project_GSB_AVITO.md) · [Team repository](https://github.com/ak1232320/rec-sys-hw1)
