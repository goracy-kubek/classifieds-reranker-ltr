from .helper import log_step

# 1. Create `item_cat_freq`, `item_mcat_freq`, `item_loc_freq`

@log_step
def create_category_freq(df):
    for col, name in [('item_cat_id', 'item_cat_freq'),
                      ('item_mcat_id', 'item_mcat_freq'),
                      ('item_loc', 'item_loc_freq')]:
        counts = df[['item_id', col]].drop_duplicates()[col].value_counts()
        df[name] = df[col].map(counts).astype('int32')
    return df

# 2. Create `item_query_cat_match`, `item_query_mcat_match`, `item_query_loc_match` (NaN when the query value is 0 or missing)

@log_step
def create_match_flags(df):
    pairs = [('item_cat_id', 'query_cat', 'item_query_cat_match'),
             ('item_mcat_id', 'query_mcat', 'item_query_mcat_match'),
             ('item_loc', 'query_loc', 'item_query_loc_match')]
    for item_col, query_col, name in pairs:
        unknown = df[query_col].isna() | (df[query_col] == 0)
        match = (df[item_col] == df[query_col]).astype('float32')
        df[name] = match.mask(unknown)                    # NaN where the query value is unknown
    return df

# 3. Create `query_item_mcat_share`, `query_item_loc_share`

@log_step
def create_query_shares(df):
    size = df.groupby('query_id')['item_id'].transform('size')
    df['query_item_mcat_share'] = (
        df.groupby(['query_id', 'item_mcat_id'])['item_id'].transform('size') / size).astype('float32')
    df['query_item_loc_share'] = (
        df.groupby(['query_id', 'item_loc'])['item_id'].transform('size') / size).astype('float32')
    return df

# 4. Mark as categories for Boosters: only `item_cat_id`, `item_mcat_id`, `item_loc`

@log_step
def mark_categories(df):
    for col in ['item_cat_id', 'item_mcat_id', 'item_loc']:
        df[col] = df[col].astype('category')
    return df

def process(df):
    create_category_freq(df)
    create_match_flags(df)
    create_query_shares(df)
    mark_categories(df)

    return df