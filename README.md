# Categorizer

## Data Preparation

### Text features
`query_text`, `item_title`, `item_description`

#### From one text alone: `query_text`, `item_title`, `item_description`
1. Length
2. Share of unique words

#### Counts:
1. Uppercase share
2. Emoji count
3. Spaced-out letters
4. Words mixing Cyrillic and Latin
5. Junk symbols (fake spaces and so on)

#### Contains: `item_title`, `item_description`
1. Has phone in text
2. Has price in text

#### Preparation:
1. Lowercase, and replace ё → е
2. Fix Latin look-alikes inside Cyrillic words
3. Lemmatization (pymorphy3)
4. Stop words: remove "и", "в", "на"…, keep "не" and "под"
5. Strip punctuation and emoji

#### Which preparation for which method:
- Embeddings: steps 1–2 only
- Character TF-IDF: steps 1–2 and 5
- Word TF-IDF, BM25, word shares: steps 1–5

#### Query vs title / query vs description (each computed separately):
1. Sentence embeddings (rubert-tiny2 | multilingual-e5 | LaBSE), cosine
2. TF-IDF on words, cosine
3. TF-IDF on character n-grams, cosine
4. BM25
5. Share of query words found / all words found / exact phrase (lemmatized)
6. Title starts with the query (title only)
7. Partial ratio, token-set ratio (title only)
8. Max similarity over description sentences (description only)

#### Within query_id (strongest 2–3 similarities, e.g. BM25 and embedding cosine):
1. percentile, X − max

#### Item vs item:
1. Duplicates: is_duplicate, copies in this query, copies in the whole dataset
2. Similarity to other items in the same query

---

### Numbers
`price`, `item_query_click_conv`

#### Transforms:
1. price → log_price, plus the "is round number" flag
2. item_query_click_conv → new ctr column with −1 to NaN

#### Within query_id (log_price):
1. percentile, X − median, X − min

#### Within query_id (item_query_click_conv):
1. percentile, X − max, is top-1

#### Within item_mcat_id and item_mcat_id × item_loc (log_price):
1. percentile
2. X − median, or the robust z-score
3. item_mcat_id × item_loc only for groups with enough items (e.g. 30+), the rest NaN

---

### Categorical
`query_cat`, `query_mcat`, `query_loc`, `item_cat_id`, `item_mcat_id`, `item_loc`

#### Encodings:
1. Mark as categories for Boosters: only `item_cat_id`, `item_mcat_id`, `item_loc`
2. Frequency/count encoding

#### Query vs item comparisons:
1. Equality flags for categories and location (NaN when the query value is 0 or missing)
2. Share of the query's items with the same item_mcat_id and item_loc

---

### ID features
`query_id`, `item_id`

1. query_id: grouping key and group size

---
### Boolean features
`title_missed`, `description_missed`

1. Use as 0/1, and check how often each is true

---
### Target encoding
`item_cat_id`, `item_mcat_id`, `item_loc`

1. CatBoost: built in via cat_features, smoothed and out-of-fold
2. LightGBM only: manual smoothed out-of-fold encoding for item_mcat_id and item_mcat_id × item_loc

Note: any feature built from item_contact must be out-of-fold.

---
### Applies to any feature group

1. Feature selection: add/remove by group for decisions, SHAP to understand the model
2. Stability checks

---

# Preparation steps

1. Convert float64 → float32

--- Text ---

1. Create `title_missed` and `description_missed`
2. Replace NaN in `item_title` and `item_description` with empty string
3. Create `?_len`, `?_share_unique` for `query_text`, `item_title`, `item_description`
4. Create counts: `?_share_uppercase`, `?_emoji_count`, `?_space_out_letters`, `?_words_cyr_latin_mix_count`, `?_fake_symbols` for `item_title`, `item_description`
5. Create bool: ?_contains_phone, ?_contains_price for `item_title`, `item_description`
6. Lowercase, replace ё → е, replace junk symbols for `item_title`, `item_description`, `query_text`
7. Fix Latin look-alikes inside Cyrillic words for `item_title`, `item_description`, `query_text`
8. Create `sim_query_item_title_emb`, `sim_query_item_description_emb` (rubert-tiny2 | multilingual-e5 | LaBSE), cosine
9. Create `sim_item_title_vs_query_items_mean_emb`
10. Create `sim_query_desc_max_sentence_emb`
11. Strip punctuation and emoji
12. Create `sim_query_title_ngrams`, `sim_query_desc_ngrams`
13. Create `sim_query_title_partial_ratio`, `sim_query_title_token_set_ratio`
14. Create `dup_hash_title_desc`
15. Lemmatization, and remove stop words (keep "не" and "под")
16. Word TF-IDF
17. Create `sim_query_title_word`, `sim_query_desc_word`
18. Create `sim_query_title_bm25`, `sim_query_desc_bm25`
19. Create `sim_query_title_word_share`, `sim_query_desc_word_share`
20. Create `sim_query_title_exact_phrase`, `sim_query_desc_exact_phrase`
21. Create `title_starts_with_query`
22. Delete text columns
23. Create `query_sim_title_bm25_percentile`, `query_sim_title_bm25_x_max`
24. Create `query_sim_title_emb_percentile`, `query_sim_title_emb_x_max`
25. Create `dup_title_desc_count_in_query`, `dup_title_desc_count_in_dataset`, `dup_title_desc_is_duplicate`

--- Numbers ---

1. Create `is_round_number`, `log_price`
2. Create `ctr` column which is `item_query_click_conv` where -1 is nan
3. Create `query_log_price_percentile`, `query_log_price_x_median`, `query_log_price_x_min`
4. Create `query_ctr_percentile`, `query_ctr_x_max`, `query_ctr_top_1` if max ctr > 0
5. Create `mcat_log_price_percentile`, `mcat_log_price_x_median`
6. Create `mcat_loc_log_price_percentile`, `mcat_loc_log_price_x_median` (groups with 30+ items, the rest NaN)

--- Categorical ---

1. Create `item_cat_freq`, `item_mcat_freq`, `item_loc_freq`
2. Create `item_query_cat_match`, `item_query_mcat_match`, `item_query_loc_match` (NaN when the query value is 0 or missing)
3. Create `query_item_mcat_share`, `query_item_loc_share`
4. Mark as categories for Boosters: only `item_cat_id`, `item_mcat_id`, `item_loc`

--- ID features ---

1. Create `group_size_in_query`

--- 

# Results

## LightGBM

| Model          | NDCG@10    |
|----------------|------------|
| Baseline LGBM  | 0.7520     |
| LGBM           | **0.7951** |

## CatBoost

**Configuration:** Groupwise loss function, `one_hot_max_size = 10`

### Training log

| Iteration | Test NDCG | Best so far (iter) | Elapsed  | Remaining |
|----------:|----------:|-------------------:|---------:|----------:|
| 0         | 0.7907    | 0.7907 (0)         | 2.69 s   | 26m 51s   |
| 100       | 0.8235    | 0.8237 (90)        | 4m 02s   | 19m 57s   |
| 200       | 0.8246    | 0.8247 (189)       | 7m 20s   | 14m 33s   |
| 300       | 0.8248    | 0.8249 (256)       | 11m 04s  | 11m 00s   |
| 400       | 0.8250    | 0.8251 (383)       | 14m 53s  | 7m 23s    |
| 500       | 0.8251    | 0.8252 (477)       | 18m 30s  | 3m 39s    |
| 599       | 0.8252    | 0.8253 (557)       | 21m 59s  | 0s        |

- **Best test score:** 0.8253 at iteration 557
- The model was trimmed to its first 558 iterations (0–557).

### Evaluation

| Model             | NDCG@10    |
|-------------------|------------|
| Baseline          | 0.7493     |
| CatBoost          | **0.7941** |

## Summary

| Model    | Baseline NDCG@10 | Model NDCG@10 | Gain        |
|----------|-----------------:|--------------:|------------:|
| LightGBM | 0.7520           | **0.7951**    | +0.0431     |
| CatBoost | 0.7493           | 0.7941        | **+0.0448** |