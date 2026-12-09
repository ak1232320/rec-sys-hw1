# Session 3 (Patrushev) — protocol fixed before the test run

Written on 2026-12-02 after the pilot on the tune cutoff 2021-03-01 and before any test-cutoff or
teaching-sample generation. Committed together with the code that produces the runs.

## Question (continued from Sessions 1–2, narrowed by the team's Session 3 results)

Does a zero-shot LLM ranker (Qwen/Qwen3-1.7B @ 70d244cc, the course's model) that reads a warm
customer's dated purchase history improve the never-bought part of the Top-10 (the free slots behind
the unchanged `latest_buy` recency prefix) over the order of the encoder shortlist it reranks, in
nDCG@10 on purchases in the next 30 days?

Why narrowed: in HW2 my ranker over past + new assets lost to `latest_buy` because it dropped past
assets that customers buy again; Starchenko's Session 3 shows that the same model copies the listing
order when it reorders past assets. The prefix is therefore fixed; the LLM only acts on the fill.

## Arms (same users, cutoffs, eligible assets, labels, prefix; only the free slots differ)

Shortlist = the first 20 never-bought eligible assets of a source order, listed to the LLM as C1..C20
in that order (candidates and their initial order fixed).

| Arm | Shortlist source | LLM | Role |
|---|---|---|---|
| `pop_fill` (= `latest_buy`) | popularity | – | initial-order control of `R_pop` |
| `llm_blend` | Kosychev: cos(Qwen3-Embedding-0.6B) + 0.75·log(1+buyers) | – | encoder only; initial-order control of `R_llm` |
| `e5_blend` | Kosychev: cos(mE5-base) + 0.03·log(1+buyers) | – | team's best fill; control of `R_e5` |
| `R_pop` | popularity | ranker | ranker only |
| **`R_llm`** | llm_blend | ranker | **MAIN (encoder + ranker)** |
| `R_e5` | e5_blend | ranker | ranker over the team's best shortlist |
| `R_llm_blind` | llm_blend | ranker without the customer's history | **ABLATION** |

λ* are Kosychev's (tuned on the three tune cutoffs; asserted against his main_metrics.json).
Contributions: encoder = `llm_blend − pop_fill`; ranker = `R_pop − pop_fill` and `R_llm − llm_blend`;
history = `R_llm − R_llm_blind`.

## Ranker

Prompt: `common_p.prompt_text` (instruction, the customer's past assets most recent first with
category, sector, industry, market, Buy count, last Buy and last Sell dates, all before the cutoff;
candidates C1..C20 with the same facts and the as-of number of earlier buyers; the task asks for the
F = 10 − |prefix| most likely candidates as a JSON array of ids). No profile, prices, amounts or labels.
mlx-lm 0.32.2 / mlx 0.32.5 on Apple M5, bfloat16 weights as published, greedy, thinking off,
max 96 new tokens, batches of 32 prompts sorted by length.

Output policy (`common_p.parse_answer`): *valid* = a JSON array of exactly F distinct known ids;
*repaired* = ids read from objects (`[{"C1": 1}]`, `{"C1": .., ..}`), unknown/duplicate ids dropped,
extra ids cut, missing slots completed from the initial order; *fallback* = no usable id → initial
order. Every case is counted; nothing is dropped. Sensitivity: the strict policy (repaired → fallback).

Pilot (tune cutoff 2021-03-01, first 160 labelled windows with a free slot, R_llm and R_llm_blind):
the only change after it was the parser (object-shaped answers are read as repaired instead of
falling back) and the batch size (64 → 32 after a Metal out-of-memory error). Pilot rates: R_llm
134 valid / 26 repaired / 0 fallback, 120 of 160 answers copy the initial order exactly.

## Evaluation sets (selection never uses future purchases or scores)

1. Teaching sample (HW2 setup): the starter's first 100 warm users at 2021-06-01, 30 days, repeats
   allowed; all 100 get lists (LLM calls for the 91 with a free slot).
2. Development test set: Kosychev's six test cutoffs 2021-06-01, 2021-09-01, 2021-12-01, 2022-03-01,
   2022-06-01, 2022-09-01; all warm as-of users of the starter. Unlabelled user-windows score 0 under
   every list, so lists (and LLM calls) are produced for the labelled windows with a free slot only;
   all-warm means divide by the warm count. This is equivalent for every metric below; it means
   invalid-output rates are measured on labelled windows (and on all 100 teaching users).

## Metrics and analysis

Primary: macro mean over the six cutoffs of mean nDCG@10 over all warm users (zero for no purchase).
Also: mean over labelled windows, mean over windows with a new-to-user purchase, counts. Four decimals.
Paired differences on labelled windows with Kosychev's customer-clustered bootstrap (2,000 resamples,
seed 0). Pre-declared reading: the LLM ranker "helps" only if `R_llm − llm_blend` (and `R_e5 − e5_blend`)
has a 95% interval above zero. Failure analysis: valid/repaired/fallback, exact copies of the initial
order, Kendall τ to it, which candidates the LLM promotes (popularity rank, shortlist position), new
purchases gained and lost, windows where nothing changes. Team combination: Starchenko's LR prefix
with any fill via the exact prefix/fill additivity (Kosychev, HW2–HW3).

Results are development results, not official benchmark scores.
