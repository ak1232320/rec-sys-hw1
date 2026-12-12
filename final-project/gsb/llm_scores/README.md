# Qwen3-8B repeat-purchase scores for the GSB customers

`gsb_pairs.jsonl.gz` holds 93,740 (customer, past asset) texts in the format of `starchenko/build_ft_data.py`:
the 13 monthly cohorts 2020-07-01 … 2021-07-01 and the 433 official customers at 2021-09-01 (7,997 pairs).
It has no labels and no date on or after the cutoff. Rebuild it with

```bash
python -B final-project/gsb/src/llm_pairs.py --package FAR_Trans_GSB_Final_433_v2
```

Score it on the server that holds the `ft8` adapter (Qwen3-8B, revision `b968826d…`), with the unchanged script:

```bash
MODEL_KEY=qwen3-8b RUN=ft8 python score_ft.py gsb_pairs.jsonl.gz ft8_gsb.jsonl ft
```

Put the result here as `ft8_gsb.jsonl` (one `{key, isin, p_yes}` per pair) and run `ranker.py select` again: it then adds
the matched pair "same ranker with / without the 8B score". The adapter was trained on labels that end before
2020-07-01, so every score in this file is out of sample.
