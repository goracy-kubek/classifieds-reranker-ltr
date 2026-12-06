import os

import pandas as pd

from preparation import general_preparation
from train_models import cat_boost

FOLDER = 'data/prepared'
SUBMISSION_NAME = 'solution.csv'


def read_path() -> str:
    path = input('Path to .parquet DataFrame: ').strip().strip('\'"')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'File not found: {path}')
    return path


def build_submission(df: pd.DataFrame) -> pd.DataFrame:
    return (df.sort_values(['query_id', 'score'], ascending=[True, False], kind='stable')
              [['query_id', 'item_id']]
              .reset_index(drop=True))

def save_submission(submission_df: pd.DataFrame, path: str) -> None:
    submission_df.to_csv(path, header=['query_id', 'item_id'], index=False)
    print(f'Saved {len(submission_df):,} rows to {path}')


def main() -> None:
    os.makedirs(FOLDER, exist_ok=True)

    path = read_path()

    prepared_df = general_preparation.process_dataset(path)
    scored_df = cat_boost.generate_score(prepared_df)

    submission_df = build_submission(scored_df)
    save_submission(submission_df, os.path.join(FOLDER, SUBMISSION_NAME))


if __name__ == '__main__':
    main()