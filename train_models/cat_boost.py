import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

CAT_COLS = ['item_cat_id', 'item_mcat_id', 'item_loc']
DROP = ['item_contact', 'query_id', 'item_id']


def _X(df, features):
    X = df[features].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(int)
    return X


def generate_score(df) -> pd.DataFrame:
    features = [c for c in df.columns if c not in DROP]

    df = df.sort_values('query_id', kind='stable')

    model = CatBoostRanker()
    model.load_model('saved/catboost_ranker.cbm')

    test_pool = Pool(_X(df, features), group_id=df.query_id, cat_features=CAT_COLS)

    df['score'] = model.predict(test_pool)

    return df