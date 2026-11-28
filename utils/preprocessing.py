from contextlib import closing
from pathlib import Path
import sqlite3
import pandas as pd

SQLITE_EXTS = {".db", ".sqlite", ".sqlite3"}


def resolve_cols(df: pd.DataFrame, cols: list[str] | None, numeric_only: bool = False) -> list[str]:
    pool = df.select_dtypes("number").columns.tolist() if numeric_only else df.columns.tolist()
    if not cols:
        return pool
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas inexistentes: {sorted(missing)}")
    if numeric_only:
        non_numeric = set(cols) - set(pool)
        if non_numeric:
            raise ValueError(f"Colunas não numéricas: {sorted(non_numeric)}")
    return list(cols)


def list_tables(path: str) -> list[str]:
    if Path(path).suffix.lower() not in SQLITE_EXTS:
        raise ValueError("list_tables só se aplica a arquivos SQLite")
    try:
        with closing(sqlite3.connect(path)) as conn:
            rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    except sqlite3.DatabaseError as e:
        raise ValueError(f"Arquivo não é um banco SQLite válido: {e}") from e
    return [r[0] for r in rows]


def list_columns(path: str, table: str | None = None) -> list[str]:
    match Path(path).suffix.lower():
        case ".csv":
            return pd.read_csv(path, nrows=0).columns.tolist()
        case ext if ext in SQLITE_EXTS:
            if table is None:
                raise ValueError("Informe o nome da tabela para arquivos .db")
            if table not in list_tables(path):
                raise ValueError(f"Tabela '{table}' não existe em {path}")
            with closing(sqlite3.connect(path)) as conn:
                rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            return [r[1] for r in rows]
        case _:
            raise ValueError(f"Formato não suportado: {Path(path).suffix}")


def read_csv(p: Path, table=None, columns=None) -> pd.DataFrame:
    return pd.read_csv(p, usecols=columns or None)


def read_sqlite(p: Path, table=None, columns=None) -> pd.DataFrame:
    if table is None:
        raise ValueError("Informe o nome da tabela para arquivos .db")

    available = list_columns(str(p), table)
    if columns:
        invalid = set(columns) - set(available)
        if invalid:
            raise ValueError(f"Colunas inexistentes: {sorted(invalid)}")
        select = ", ".join(f'"{c}"' for c in columns)
    else:
        select = "*"

    with closing(sqlite3.connect(p)) as conn:
        return pd.read_sql(f'SELECT {select} FROM "{table}"', conn)


READERS = {
    ".csv": read_csv,
    ".db": read_sqlite,
    ".sqlite": read_sqlite,
    ".sqlite3": read_sqlite,
}


def load_data(path: str, table: str | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    p = Path(path)
    reader = READERS.get(p.suffix.lower())
    if reader is None:
        raise ValueError(f"Formato não suportado: {p.suffix}")
    return reader(p, table, columns)


def convert_db(path: str, table: str, save_path: str) -> None:
    load_data(path, table).to_csv(save_path, index=False)


def drop_nulls(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    return df.dropna(subset=resolve_cols(df, cols))


def fill_mean(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    cols = resolve_cols(out, cols, numeric_only=True)
    out[cols] = out[cols].fillna(out[cols].mean())
    return out


def fill_median(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    cols = resolve_cols(out, cols, numeric_only=True)
    out[cols] = out[cols].fillna(out[cols].median())
    return out


def fill_zero(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    cols = resolve_cols(out, cols)
    out[cols] = out[cols].fillna(0)
    return out


NULL_STRATEGIES = {
    "exclude_values": drop_nulls,
    "mean": fill_mean,
    "median": fill_median,
    "zero": fill_zero,
}


def handle_nulls(df: pd.DataFrame, strategy: str, cols: list[str] | None = None) -> pd.DataFrame:
    func = NULL_STRATEGIES.get(strategy)
    if func is None:
        raise ValueError(f"Estratégia inválida: '{strategy}'. Opções: {list(NULL_STRATEGIES)}")
    return func(df, cols)


def min_max(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    cols = resolve_cols(out, cols, numeric_only=True)

    mins = out[cols].min()
    rng = (out[cols].max() - mins).replace(0, 1)

    out[cols] = (out[cols] - mins) / rng
    return out


def z_score(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    cols = resolve_cols(out, cols, numeric_only=True)

    std = out[cols].std().replace(0, 1)
    out[cols] = (out[cols] - out[cols].mean()) / std
    return out


NORMALIZATION_TYPES = {
    "min_max": min_max,
    "z_score": z_score,
}


def normalization(df: pd.DataFrame, method: str, cols: list[str] | None = None) -> pd.DataFrame:
    func = NORMALIZATION_TYPES.get(method)
    if func is None:
        raise ValueError(f"Método inválido: '{method}'. Opções: {list(NORMALIZATION_TYPES)}")
    return func(df, cols)