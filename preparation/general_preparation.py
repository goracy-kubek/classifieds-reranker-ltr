import pandas as pd

from . import categorical_preparation, id_preparation, number_preparation, text_preparation
from .helper import log_step

@log_step
def floats64_to_32(df: pd.DataFrame) -> pd.DataFrame:
    for col, dtype in df.dtypes.items():
        if dtype == "float64":
            df[col] = df[col].astype("float32")
    return df

def process(df):
    floats64_to_32(df)
    text_preparation.process(df)
    number_preparation.process(df)
    categorical_preparation.process(df)
    id_preparation.process(df)

    return df

def process_dataset(path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return process(df)