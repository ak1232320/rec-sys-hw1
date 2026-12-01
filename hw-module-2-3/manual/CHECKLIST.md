# Ручная проверка для отчёта Session 3 (делает Алексей, не Claude)

ДЗ3 требует лично проверить хотя бы один важный результат, **включая небольшой расчёт вручную**,
и описать, как именно. Ниже три проверки по 5–15 минут. Сделайте хотя бы первую и напишите
мне, что подтвердилось. До этого раздел «What I personally verified» в отчёте остаётся жёлтым TODO.

## 1. Один клиент: смесь «косинус + λ·log(1 + покупатели)» руками (главная проверка)

Всё нужное лежит в `manual/handcheck.json` (его пишет `src/handcheck.py`): клиент из тестового
среза, у которого LLM-добивка с приором выиграла у популярности.

1. В `../hw-module-2-1/data_raw/FAR-Trans/transactions.csv` отфильтровать `customerID` по значению
   `customer_id` из файла. Проверить, что покупки (`Buy`) до `cutoff` совпадают с
   `history_buy_counts`, а покупка из `relevant_in_window` сделана в окне `cutoff` … `window_end_exclusive`.
   Строки с отрицательным `transactionID` — реконструированные начальные позиции, стартер их исключает.
2. В `assets_only_in_latest_buy` и `assets_only_in_llm_blend` для каждого актива пересчитать на
   калькуляторе `score = cosine + λ · ln(1 + buyers)` (λ = `lambda_star`, ln — натуральный логарифм)
   и убедиться, что у активов из `llm_blend` score выше, чем у вытесненных.
3. Посчитать nDCG@10 руками для обоих списков (`latest_buy_list`, `llm_blend_list`): найти позицию
   купленного актива, DCG = Σ 1/log2(позиция + 1), idealDCG = Σ_{k=1..min(10, число покупок)} 1/log2(k + 1).
   Сравнить с `ndcg_latest_buy` и `ndcg_llm_blend`.
4. По желанию: для одного актива из п. 2 проверить `buyers_before_cutoff` в Excel: фильтр
   `ISIN` = этот актив, `transactionType` = Buy, дата < cutoff, затем «Удалить дубликаты» по `customerID`.

## 2. Воспроизведение LLM-бейзлайна курса

1. Открыть `outputs/course_encoder/reproduction.json` и `course/far-trans-llm/HW2_RESULTS.md`:
   `llmrec_encoder` 0.0254 / 0.2306 и `original_text_cbf` 0.0235 / 0.2140 совпадают с опубликованными.
2. Открыть `kaggle/output/manifest.json`: модель `Qwen/Qwen3-1.7B`, ревизия `70d244cc…`,
   transformers 4.57.6, Tesla T4, `outside_course_rule_1_to_40_words` = 0, `repeat_identical` = 40 из 40.
3. Открыть 5–10 строк `kaggle/output/generations.jsonl` и посмотреть на «парафразы»: примерно половина
   просто повторяет исходный JSON (в отчёте: 357 из 736). Это наблюдение стоит подтвердить глазами.

## 3. На вход моделей не попадают будущее и клиенты

1. `kaggle/input/paraphrase_prompts.json`: только промпт курса и JSON с полями актива
   (name, category, subcategory, sector, industry, market). Нет дат, ID клиентов, сумм.
2. По желанию: `python -m unittest discover -s tests -v`, тест
   `test_fill_inputs_are_blind_to_rows_at_or_after_the_cutoff` удаляет все строки с датой ≥ cutoff
   и проверяет, что история, популярность и описания активов не меняются.
