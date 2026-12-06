import numpy as np

from .helper import log_step

# 1. Create `is_round_number`, `log_price`

@log_step
def create_price_basics(df):
    df['is_round_number'] = ((df['price'] % 1000 == 0) & (df['price'] > 0)).astype('int8')
    df['log_price'] = np.log1p(df['price'].clip(lower=0)).astype('float32')
    return df

# 2. Create `ctr` column which is `item_query_click_conv` where -1 is nan

@log_step
def create_ctr(df):
    df['ctr'] = df['item_query_click_conv'].replace(-1, np.nan).astype('float32')
    return df

# 3. Create `query_log_price_percentile`, `query_log_price_x_median`, `query_log_price_x_min`

@log_step
def create_query_price_features(df):
    g = df.groupby('query_id')['log_price']
    df['query_log_price_percentile'] = g.rank(pct=True).astype('float32')
    df['query_log_price_x_median'] = (df['log_price'] - g.transform('median')).astype('float32')
    df['query_log_price_x_min'] = (df['log_price'] - g.transform('min')).astype('float32')
    return df

# 4. Create `query_ctr_percentile`, `query_ctr_x_max`, `query_ctr_top_1` if max ctr > 0

@log_step
def create_query_ctr_features(df):
    g = df.groupby('query_id')['ctr']
    q_max = g.transform('max')
    df['query_ctr_percentile'] = g.rank(pct=True).astype('float32')
    df['query_ctr_x_max'] = (df['ctr'] - q_max).astype('float32')
    df['query_ctr_top_1'] = ((df['ctr'] == q_max) & (q_max > 0)).astype('int8')
    return df

# 5. Create `mcat_log_price_percentile`, `mcat_log_price_x_median`

@log_step
def create_mcat_price_features(df):
    items = df[['item_id', 'item_mcat_id', 'log_price']].drop_duplicates('item_id')
    g = items.groupby('item_mcat_id')['log_price']
    items['pct'] = g.rank(pct=True)
    items['x_median'] = items['log_price'] - g.transform('median')

    items = items.set_index('item_id')
    df['mcat_log_price_percentile'] = df['item_id'].map(items['pct']).astype('float32')
    df['mcat_log_price_x_median'] = df['item_id'].map(items['x_median']).astype('float32')
    return df

# 6. Create `mcat_loc_log_price_percentile`, `mcat_loc_log_price_x_median` (groups with 30+ items, the rest NaN)

@log_step
def create_mcat_loc_price_features(df, min_items=30):
    items = df[['item_id', 'item_mcat_id', 'item_loc', 'log_price']].drop_duplicates('item_id')
    g = items.groupby(['item_mcat_id', 'item_loc'])['log_price']
    big = g.transform('size') >= min_items                       # only groups with enough items
    items['pct'] = g.rank(pct=True).where(big)
    items['x_median'] = (items['log_price'] - g.transform('median')).where(big)

    items = items.set_index('item_id')
    df['mcat_loc_log_price_percentile'] = df['item_id'].map(items['pct']).astype('float32')
    df['mcat_loc_log_price_x_median'] = df['item_id'].map(items['x_median']).astype('float32')
    return df

def process(df):
    create_price_basics(df)
    create_ctr(df)
    create_query_price_features(df)
    create_query_ctr_features(df)
    create_mcat_price_features(df)
    create_mcat_loc_price_features(df)

    return df