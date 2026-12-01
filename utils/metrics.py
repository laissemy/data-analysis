import pandas as pd
import numpy as np
from utils.preprocessing import resolve_cols


def mean(df: pd.DataFrame, cols: list[str] | None = None) -> pd.Series:
    return df[resolve_cols(df, cols, numeric_only=True)].mean()


def std(df: pd.DataFrame, cols: list[str] | None = None) -> pd.Series:
    return df[resolve_cols(df, cols, numeric_only=True)].std()


def ampl(df: pd.DataFrame, cols: list[str] | None = None) -> pd.Series:
    num_df = df[resolve_cols(df, cols, numeric_only=True)]
    return num_df.max() - num_df.min()


def quartis(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    return df[resolve_cols(df, cols, numeric_only=True)].quantile([0.25, 0.5, 0.75])


def corr(df: pd.DataFrame, cols: list[str] | None = None, method: str = "pearson") -> pd.DataFrame:
    return df[resolve_cols(df, cols, numeric_only=True)].corr(method=method)


def rank_corr(df: pd.DataFrame, cols: list[str] | None = None, method: str = "pearson") -> pd.Series:
    matrix = corr(df, cols, method)
    mask = np.triu(np.ones(matrix.shape), k=1).astype(bool)
    pairs = matrix.where(mask).unstack().dropna()
    return pairs.reindex(pairs.abs().sort_values(ascending=False).index)


def rolling_mean(df: pd.DataFrame, cols: list[str] | None = None, window: int = 7) -> pd.DataFrame:
    return df[resolve_cols(df, cols, numeric_only=True)].rolling(window=window).mean()
