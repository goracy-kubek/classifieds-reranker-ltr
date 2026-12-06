from .helper import log_step


@log_step
def create_group_size(df):
    df['group_size_in_query'] = df.groupby('query_id')['item_id'].transform('size').astype('int32')
    return df

def process(df):
    create_group_size(df)

    return df