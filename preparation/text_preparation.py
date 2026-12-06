import gc
import os
import re
import unicodedata
from glob import glob

import emoji
import joblib
import numpy as np
import pandas as pd
import pymorphy3
import torch
from datetime import datetime
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist
from scipy import sparse
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .helper import log_step

# 1. Create `title_missed` and `description_missed`

@log_step
def create_missed(df) -> pd.DataFrame:
    """1. Create `title_missed` and `description_missed`"""

    df['title_missed'] = df.item_title.isna()
    df['description_missed'] = df.item_description.isna()

    return df

# 2. Replace NaN in `item_title` and `item_description` with empty string

@log_step
def replace_nan(df) -> pd.DataFrame:
    """2. Replace NaN in `item_title` and `item_description` with empty string"""

    df.item_title = df.item_title.fillna('')
    df.item_description = df.item_description.fillna('')

    return df

# 3. Create `?_len`, `?_share_unique` for `query_text`, `item_title`, `item_description`

def _share_unique(text: str) -> float:
    words = re.findall(r'\w+', text.lower())
    if not words:
        return 0.0
    return len(set(words)) / len(words)

@log_step
def create_len_and_share_unique(df):
    for col in ['query_text', 'item_title', 'item_description']:
        df[col + '_len'] = df[col].str.len().astype('int32')
        df[col + '_share_unique'] = df[col].map(_share_unique).astype('float32')
    return df

# 4. Create counts: `?_share_uppercase`, `?_emoji_count`, `?_space_out_letters`, `?_words_cyr_latin_mix_count`, `?_fake_symbols`
# for `item_title`, `item_description`

WORD = re.compile(r'\w+')
UPPER = re.compile(r'[A-ZА-ЯЁ]')
LETTER = re.compile(r'[A-Za-zА-Яа-яЁё]')
SPACED = re.compile(r'(?<!\w)(?:[^\W\d_][ \t]+){3,}[^\W\d_](?!\w)')
CYR = re.compile(r'[А-Яа-яЁё]')
LAT = re.compile(r'[A-Za-z]')
FAKE = re.compile(
    '['
        '\u200b-\u200f'           # zero-width spaces and joiners, direction marks
        '\u2060-\u2064\ufeff'     # word joiner, invisible operators, BOM
        '\u00ad'                  # soft hyphen
        '\u00a0\u2000-\u200a\u202f\u205f\u3000'   # non-breaking and other odd spaces
        '\U0001D400-\U0001D7FF'   # decorative letters: 𝐕𝐲𝐤𝐮𝐩, 𝕍
        '\u2460-\u24FF'           # circled letters and numbers: Ⓥ ①
        '\uFF01-\uFF5E'           # fullwidth letters: Ｖｙｋｕｐ
    ']'
)

def _share_uppercase(text: str) -> float:
    letters = len(LETTER.findall(text))
    if not letters:
        return 0.0
    return len(UPPER.findall(text)) / letters

def _emoji_count(text: str) -> int:
    return emoji.emoji_count(text)

def _space_out_letters(text: str) -> int:
    return int(bool(SPACED.search(text)))

def _words_cyr_latin_mix_count(text: str) -> int:
    return sum(1 for w in WORD.findall(text) if CYR.search(w) and LAT.search(w))

def _fake_symbols(text: str) -> int:
    return len(FAKE.findall(text))

@log_step
def create_counts(df):
    for col in ['item_title', 'item_description']:
        df[col + '_share_uppercase'] = df[col].map(_share_uppercase).astype('float32')
        df[col + '_emoji_count'] = df[col].map(_emoji_count).astype('int32')
        df[col + '_space_out_letters'] = df[col].map(_space_out_letters).astype('int8')
        df[col + '_words_cyr_latin_mix_count'] = df[col].map(_words_cyr_latin_mix_count).astype('int32')
        df[col + '_fake_symbols'] = df[col].map(_fake_symbols).astype('int32')
    return df

# 5. Create bool: ?_contains_phone, ?_contains_price for `item_title`, `item_description`

PHONE = re.compile(r'(?<!\d)(?:\+7|8)[\s\-().]*\d(?:[\s\-().]*\d){9}(?!\d)')
PRICE = re.compile(
    r'(?<!\d)\d[\d\s.,]*\s*'
    r'(?:₽|руб|р\.|р\b|тыс|т\.р|т\.?\s?р)',
    re.IGNORECASE
)

def _contains_phone(text: str) -> int:
    return int(bool(PHONE.search(text)))

def _contains_price(text: str) -> int:
    return int(bool(PRICE.search(text)))

@log_step
def create_bool(df):
    for col in ['item_title', 'item_description']:
        df[col + '_contains_phone'] = df[col].map(_contains_phone).astype('int8')
        df[col + '_contains_price'] = df[col].map(_contains_price).astype('int8')
    return df

# 6. Lowercase, replace ё → е, replace junk symbols for `item_title`, `item_description`, `query_text`
# 7. Fix Latin look-alikes inside Cyrillic words for `item_title`, `item_description`, `query_text`

ZERO_WIDTH = re.compile('[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]')
LOOKALIKES = str.maketrans('aeopcxykmhtb', 'аеорсхукмнтв')
CYR = re.compile(r'[а-яё]')

def _fix_lookalikes(text: str) -> str:
    return ' '.join(w.translate(LOOKALIKES) if CYR.search(w) else w for w in text.split())

def _replace_junk_symbols(text: str) -> str:
    text = unicodedata.normalize('NFKC', text)
    return ZERO_WIDTH.sub('', text)   

def _replace_yo_to_e(s):
    return s.replace('ё', 'е')

def _make_lowercase(s):
    return s.lower()

def _fix_text(s):
    return _fix_lookalikes(
           _replace_yo_to_e(
           _make_lowercase(
           _replace_junk_symbols(s))))

@log_step
def fix_symbols(df):
    for col in ['item_title', 'item_description', 'query_text']:
        print('Doing for column: ' + col)
        df[col] = df[col].map(_fix_text)
    return df

# 8. Create `sim_query_item_title_emb`, `sim_query_item_description_emb` (rubert-tiny2 | multilingual-e5 | LaBSE), cosine
# Implement rubert-tiny2
# 9. Create `sim_item_title_vs_query_items_mean_emb`

model = SentenceTransformer('cointegrated/rubert-tiny2', device='mps') # Apple GPU
model.max_seq_length = 256               
BATCH_SIZE = 10000
FOLDER = 'saved/rubert'
os.makedirs(FOLDER, exist_ok=True)

def _encode_unique(s: pd.Series, batch_size=128):
    ids, uniques = pd.factorize(s)
    emb = model.encode(
        list(uniques),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    
    return ids, emb.astype('float32')

def _rowwise_cos(a_ids, a_emb, b_ids, b_emb, chunk=200_000):
    out = np.empty(len(a_ids), dtype='float32')
    for i in range(0, len(a_ids), chunk):
        sl = slice(i, i + chunk)
        out[sl] = (a_emb[a_ids[sl]] * b_emb[b_ids[sl]]).sum(axis=1)
    return out

def _get_filename(name, start, end):
    return f'{name}_{start:09d}_{end:09d}.npy'

@log_step
def _generage_data(name):
    paths = sorted(glob(f'{FOLDER}/{name}_*.npy'))
    return np.concatenate([np.load(p) for p in paths])

def _encode(df, name):
    ids, uniques = pd.factorize(df[name])
    uniques = list(uniques)

    for i in range(0, len(uniques), BATCH_SIZE):
        print(f'Start encode {name}, idx: {i} time: {datetime.now()}')
        path = f'{FOLDER}/{_get_filename(name, i, i + BATCH_SIZE)}'
        if os.path.exists(path):
            continue

        val = uniques[i:i + BATCH_SIZE]
        emb = model.encode(val, batch_size=128, normalize_embeddings=True,
                           show_progress_bar=True).astype('float32')
        np.save(path, emb)
        del emb
        torch.mps.empty_cache()

    return ids, _generage_data(name)

@log_step
def _create_title_vs_query_mean(df, t_ids, t_emb):
    q, _ = pd.factorize(df['query_id'])
    
    m = sparse.csr_matrix((np.ones(len(q), dtype='float32'), (q, t_ids)),
                          shape=(q.max() + 1, len(t_emb)))
    mean = m @ t_emb
    mean /= np.linalg.norm(mean, axis=1, keepdims=True) + 1e-9
    df['sim_item_title_vs_query_items_mean_emb'] = _rowwise_cos(t_ids, t_emb, q, mean.astype('float32'))
    
    return df
    
@log_step
def create_embeddings(df):
    d_ids, d_emb = _encode(df, 'item_description')
    q_ids, q_emb = _encode(df, 'query_text')
    t_ids, t_emb = _encode(df, 'item_title')

    print('create_embeddings - Start cosine')
    df['sim_query_title_emb'] = _rowwise_cos(q_ids, q_emb, t_ids, t_emb)
    df['sim_query_desc_emb']  = _rowwise_cos(q_ids, q_emb, d_ids, d_emb)

    print('create_embeddings - Fill empty')
    df.loc[df['item_title'] == '', 'sim_query_title_emb'] = np.nan
    df.loc[df['item_description'] == '', 'sim_query_desc_emb'] = np.nan

    _create_title_vs_query_mean(df, t_ids, t_emb)
    
    return df

# 11. Strip punctuation and emoji

NON_WORD = re.compile(r'[^\w\s]|_')
SPACES = re.compile(r'\s+')

def _strip_punct(text: str) -> str:
    return SPACES.sub(' ', NON_WORD.sub(' ', text)).strip()

def _apply_unique(s: pd.Series, func) -> pd.Series:
    codes, uniques = pd.factorize(s)
    return pd.Series(pd.Series(uniques).map(func).to_numpy()[codes], index=s.index)

@log_step
def strip_punctuation(df):
    for col in ['query_text', 'item_title', 'item_description']:
        df[col] = _apply_unique(df[col], _strip_punct)
    return df

# 12. Create `sim_query_title_ngrams`, `sim_query_desc_ngrams`
# Skipped: sim_query_desc_ngrams


STORAGE = 'saved/tfidf/ngrams_vectorizer.joblib'
os.makedirs(os.path.dirname(STORAGE), exist_ok=True)

def _rowwise_sparse_cos(A, a_ids, B, b_ids, chunk=500_000):
    out = np.empty(len(a_ids), dtype='float32')
    for i in range(0, len(a_ids), chunk):
        sl = slice(i, i + chunk)
        out[sl] = np.asarray(A[a_ids[sl]].multiply(B[b_ids[sl]]).sum(axis=1)).ravel()
    return out

@log_step
def create_ngram_similarity(df):
    q_ids, q_uni = pd.factorize(df['query_text'])
    t_ids, t_uni = pd.factorize(df['item_title'])

    if os.path.exists(STORAGE):
        vec = joblib.load(STORAGE)
    else:
        vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5,
                              max_features=300_000, sublinear_tf=True, dtype=np.float32)
        vec.fit(np.concatenate([q_uni, t_uni]))
        joblib.dump(vec, STORAGE)

    Q = vec.transform(q_uni)
    T = vec.transform(t_uni)

    df['sim_query_title_ngrams'] = _rowwise_sparse_cos(Q, q_ids, T, t_ids)
    df.loc[df['item_title'] == '', 'sim_query_title_ngrams'] = np.nan
    del Q, T
    
    return df

# 13. Create `sim_query_title_partial_ratio`, `sim_query_title_token_set_ratio`

@log_step
def create_fuzzy_similarity(df):
    keys = df['query_text'] + '\x00' + df['item_title']
    codes, uniq = pd.factorize(keys)
    pairs = pd.Series(uniq).str.split('\x00', n=1, expand=True)
    q, t = pairs[0].tolist(), pairs[1].tolist()

    partial   = cpdist(q, t, scorer=fuzz.partial_ratio,   workers=-1, dtype=np.float32)
    token_set = cpdist(q, t, scorer=fuzz.token_set_ratio, workers=-1, dtype=np.float32)

    df['sim_query_title_partial_ratio']   = partial[codes] / 100
    df['sim_query_title_token_set_ratio'] = token_set[codes] / 100
    df.loc[df['item_title'] == '', ['sim_query_title_partial_ratio', 'sim_query_title_token_set_ratio']] = np.nan
    
    return df

# 14. Create `dup_hash_title_desc`

def _hash_column(s: pd.Series) -> np.ndarray:
    codes, uniques = pd.factorize(s) 
    return pd.util.hash_array(np.asarray(uniques, dtype=object))[codes]

@log_step
def create_dup_hash(df):
    h_title = _hash_column(df['item_title'])
    h_desc  = _hash_column(df['item_description'])
    df['dup_hash_title_desc'] = h_title * np.uint64(1_000_003) ^ h_desc
    return df

# 15. Lemmatization, and remove stop words (keep "не" and "под")

morph = pymorphy3.MorphAnalyzer()

STOP_WORDS = {
    'и', 'в', 'во', 'на', 'с', 'со', 'к', 'ко', 'по', 'о', 'об', 'обо', 'от', 'до', 'из', 'у',
    'за', 'для', 'при', 'про', 'через', 'над', 'а', 'но', 'или', 'либо', 'да', 'же', 'ли',
    'бы', 'то', 'что', 'чтобы', 'как', 'так', 'также', 'тоже', 'это', 'этот', 'тот', 'вот',
    'я', 'мы', 'вы', 'он', 'она', 'оно', 'они', 'ты', 'мой', 'наш', 'ваш', 'свой', 'весь',
    'быть', 'есть', 'уже', 'еще', 'лишь', 'только', 'очень',
}

@log_step
def lemmatize_columns(df, cols=('query_text', 'item_title', 'item_description')):
    # 1. unique texts per column
    factorized = {c: pd.factorize(df[c]) for c in cols}

    # 2. all unique words across all columns → lemma, once each
    vocab = set()
    for _, uniques in factorized.values():
        for text in uniques:
            vocab.update(text.split())
    lemma = {w: morph.parse(w)[0].normal_form for w in vocab}
    print(f'lemmatized {len(lemma):,} unique words', flush=True)

    # 3. rebuild each unique text from lemmas, drop stop words, map back to rows
    for c, (codes, uniques) in factorized.items():
        clean = [' '.join(l for l in (lemma[w] for w in t.split()) if l not in STOP_WORDS)
                 for t in uniques]
        df[c] = np.asarray(clean, dtype=object)[codes]
    return df

# 17. Create `sim_query_title_word`, `sim_query_desc_word`

WORD_STORAGE = 'saved/tfidf/word_vectorizer.joblib'
os.makedirs(os.path.dirname(WORD_STORAGE), exist_ok=True)

def _rowwise_sparse_cos(A, a_ids, B, b_ids, chunk=500_000):
    out = np.empty(len(a_ids), dtype='float32')
    for i in range(0, len(a_ids), chunk):
        sl = slice(i, i + chunk)
        out[sl] = np.asarray(A[a_ids[sl]].multiply(B[b_ids[sl]]).sum(axis=1)).ravel()
    return out
    
@log_step
def create_word_similarity(df):
    q_ids, q_uni = pd.factorize(df['query_text'])
    t_ids, t_uni = pd.factorize(df['item_title'])

    if os.path.exists(WORD_STORAGE):
        vec = joblib.load(WORD_STORAGE)
    else:
        vec = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=5,
                              max_features=300_000, sublinear_tf=True, dtype=np.float32)
        vec.fit(np.concatenate([q_uni, t_uni]))
        joblib.dump(vec, WORD_STORAGE)

    Q = vec.transform(q_uni)
    T = vec.transform(t_uni)

    df['sim_query_title_word'] = _rowwise_sparse_cos(Q, q_ids, T, t_ids)
    df.loc[df['item_title'] == '', 'sim_query_title_word'] = np.nan
    del Q, T

    return df

# 18. Create `sim_query_title_bm25`, `sim_query_desc_bm25`

BM25_STORAGE = 'saved/bm25'
os.makedirs(BM25_STORAGE, exist_ok=True)
K1, B = 1.2, 0.75

def _bm25_fit(docs):
    """Vocabulary, IDF and average length from a set of documents."""
    cv = CountVectorizer(min_df=3, max_features=500_000, dtype=np.float32)
    X = cv.fit_transform(docs)
    n = X.shape[0]
    df_ = np.bincount(X.indices, minlength=X.shape[1])            # documents containing each word
    idf = np.log((n - df_ + 0.5) / (df_ + 0.5) + 1).astype(np.float32)
    return {'cv': cv, 'idf': idf, 'avgdl': float(X.sum() / n)}


def _bm25_load_or_fit(name, docs):
    path = f'{BM25_STORAGE}/{name}.joblib'
    if os.path.exists(path):
        return joblib.load(path)
    model = _bm25_fit(docs)
    joblib.dump(model, path)
    return model


def _bm25_doc_weights(texts, model):
    """BM25 weight of each word in each document."""
    X = model['cv'].transform(texts).tocsr()
    dl = np.asarray(X.sum(axis=1)).ravel()
    norm = K1 * (1 - B + B * dl / model['avgdl'])
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    X.data = X.data * (K1 + 1) / (X.data + norm[rows]) * model['idf'][X.indices]
    return X


def _query_words(texts, model):
    """1 for each word present in the query."""
    Q = model['cv'].transform(texts).tocsr()
    Q.data[:] = 1
    return Q


@log_step
def create_bm25(df, desc_chunk=100_000):
    q_ids, q_uni = pd.factorize(df['query_text'])
    t_ids, t_uni = pd.factorize(df['item_title'])
    d_ids, d_uni = pd.factorize(df['item_description'])

    # query ↔ title
    m_t = _bm25_load_or_fit('title', t_uni)
    Qt = _query_words(q_uni, m_t)
    Wt = _bm25_doc_weights(t_uni, m_t)
    df['sim_query_title_bm25'] = _rowwise_sparse_cos(Qt, q_ids, Wt, t_ids)   # dot product
    del Qt, Wt

    # query ↔ description: stats from a sample, scores in chunks
    rng = np.random.default_rng(42)
    sample = d_uni[rng.choice(len(d_uni), size=min(300_000, len(d_uni)), replace=False)]
    m_d = _bm25_load_or_fit('desc', sample)
    Qd = _query_words(q_uni, m_d)

    out = np.empty(len(df), dtype='float32')
    order = np.argsort(d_ids, kind='stable')
    sorted_d = d_ids[order]
    for s in range(0, len(d_uni), desc_chunk):
        e = min(s + desc_chunk, len(d_uni))
        Wd = _bm25_doc_weights(d_uni[s:e], m_d)
        lo, hi = np.searchsorted(sorted_d, [s, e])
        rows = order[lo:hi]
        out[rows] = np.asarray(Qd[q_ids[rows]].multiply(Wd[d_ids[rows] - s]).sum(axis=1)).ravel()
    df['sim_query_desc_bm25'] = out

    df.loc[df['item_title'] == '', 'sim_query_title_bm25'] = np.nan
    df.loc[df['item_description'] == '', 'sim_query_desc_bm25'] = np.nan
    return df

# 19. Create `sim_query_title_word_share`, `sim_query_desc_word_share`

@log_step
def create_word_share(df):
    q_ids, q_uni = pd.factorize(df['query_text'])
    t_ids, t_uni = pd.factorize(df['item_title'])
    d_ids, d_uni = pd.factorize(df['item_description'])

    # vocabulary = words that appear in queries; 1 if the word is present
    cv = CountVectorizer(binary=True, token_pattern=r'(?u)\b\w+\b', dtype=np.float32)
    Q = cv.fit_transform(q_uni).tocsr()
    T = cv.transform(t_uni).tocsr()
    D = cv.transform(d_uni).tocsr()

    q_len = np.diff(Q.indptr).astype('float32')       # number of unique words per query
    q_len[q_len == 0] = np.nan                          # empty query → NaN

    df['sim_query_title_word_share'] = _rowwise_sparse_cos(Q, q_ids, T, t_ids) / q_len[q_ids]
    df['sim_query_desc_word_share']  = _rowwise_sparse_cos(Q, q_ids, D, d_ids) / q_len[q_ids]

    df.loc[df['item_title'] == '', 'sim_query_title_word_share'] = np.nan
    df.loc[df['item_description'] == '', 'sim_query_desc_word_share'] = np.nan
    
    return df

# 20. Create `sim_query_title_exact_phrase`, `sim_query_desc_exact_phrase`

def _exact_phrase(q_ids, q_uni, d_ids, d_uni):
    # unique (query, document) pairs as numbers, so no combined strings are created
    d_max = np.int64(len(d_uni))
    keys = q_ids.astype(np.int64) * d_max + d_ids
    pair_keys, inverse = np.unique(keys, return_inverse=True)

    q_pad = [f' {q} ' for q in q_uni]
    d_pad = [f' {d} ' for d in d_uni]
    res = np.fromiter((q_pad[k // d_max] in d_pad[k % d_max] for k in pair_keys),
                      dtype=np.int8, count=len(pair_keys))
    return res[inverse]

@log_step
def create_exact_phrase(df):
    q_ids, q_uni = pd.factorize(df['query_text'])
    t_ids, t_uni = pd.factorize(df['item_title'])
    d_ids, d_uni = pd.factorize(df['item_description'])

    df['sim_query_title_exact_phrase'] = _exact_phrase(q_ids, q_uni, t_ids, t_uni)
    df['sim_query_desc_exact_phrase']  = _exact_phrase(q_ids, q_uni, d_ids, d_uni)
    return df

# 21. Create `title_starts_with_query`

@log_step
def create_title_starts_with_query(df):
    q_ids, q_uni = pd.factorize(df['query_text'])
    t_ids, t_uni = pd.factorize(df['item_title'])

    t_max = np.int64(len(t_uni))
    keys = q_ids.astype(np.int64) * t_max + t_ids
    pair_keys, inverse = np.unique(keys, return_inverse=True)

    q_pad = [f'{q} ' for q in q_uni]
    t_pad = [f'{t} ' for t in t_uni]
    res = np.fromiter((t_pad[k % t_max].startswith(q_pad[k // t_max]) for k in pair_keys),
                      dtype=np.int8, count=len(pair_keys))

    df['title_starts_with_query'] = res[inverse]
    return df

# 22. Delete text columns

@log_step
def delete_text_columns(df):
    df.drop(columns=['query_text', 'item_title', 'item_description'], inplace=True)
    gc.collect()
    return df

# 23. Create `query_sim_title_bm25_percentile`, `query_sim_title_bm25_x_max`

@log_step
def create_query_bm25_features(df):
    g = df.groupby('query_id')['sim_query_title_bm25']
    df['query_sim_title_bm25_percentile'] = g.rank(pct=True).astype('float32')
    df['query_sim_title_bm25_x_max'] = (df['sim_query_title_bm25'] - g.transform('max')).astype('float32')
    return df

# 24. Create `query_sim_title_emb_percentile`, `query_sim_title_emb_x_max`

def _add_query_rank_features(df, col, prefix):
    g = df.groupby('query_id')[col]
    df[f'{prefix}_percentile'] = g.rank(pct=True).astype('float32')
    df[f'{prefix}_x_max'] = (df[col] - g.transform('max')).astype('float32')
    return df

@log_step
def create_query_emb_features(df):
    return _add_query_rank_features(df, 'sim_query_title_emb', 'query_sim_title_emb')

# 25. Create `dup_title_desc_count_in_query`, `dup_title_desc_count_in_dataset`, `dup_title_desc_is_duplicate`

@log_step
def create_duplicate_features(df):
    h = 'dup_hash_title_desc'

    # copies of this ad among the query's results
    df['dup_title_desc_count_in_query'] = (
        df.groupby(['query_id', h])['item_id'].transform('size').astype('int32'))

    # how many different items share this text across the whole dataset
    counts = df[[h, 'item_id']].drop_duplicates()[h].value_counts()
    df['dup_title_desc_count_in_dataset'] = df[h].map(counts).astype('int32')

    df['dup_title_desc_is_duplicate'] = (df['dup_title_desc_count_in_query'] > 1).astype('int8')
    return df


def process(df):
    create_missed(df)
    replace_nan(df)
    create_len_and_share_unique(df)
    create_counts(df)
    create_bool(df)
    fix_symbols(df)
    create_embeddings(df)
    strip_punctuation(df)
    create_ngram_similarity(df)
    create_fuzzy_similarity(df)
    create_dup_hash(df)
    lemmatize_columns(df)
    create_word_similarity(df)
    create_bm25(df)
    create_word_share(df)
    create_exact_phrase(df)
    create_title_starts_with_query(df)
    delete_text_columns(df)
    create_query_bm25_features(df)
    create_query_emb_features(df)
    create_duplicate_features(df)