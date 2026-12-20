import csv
import re

import numpy as np
import pandas as pd

TARGET_HINTS = {"churn", "target", "label", "class", "outcome", "y", "default", "survived", "price", "sales"}


def read_csv_safe(path, nrows=None) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=enc) as f:
                head = f.read(8192)
            try:
                sep = csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
            except csv.Error:
                sep = ","
            df = pd.read_csv(path, sep=sep, encoding=enc, nrows=nrows, low_memory=False)
            break
        except UnicodeDecodeError as e:
            last = e
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            raise ValueError(f"Cannot parse CSV: {e}") from e
    else:
        raise ValueError(f"Cannot decode CSV: {last}")
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].replace(r"^\s*$", np.nan, regex=True)
    return df


def numeric_like(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_numeric_dtype(s):
        return True
    nn = s.dropna()
    if nn.empty:
        return False
    conv = pd.to_numeric(nn.astype(str).str.strip(), errors="coerce")
    return bool(conv.notna().mean() >= 0.9)


def detect_task(s: pd.Series):
    nn = s.dropna()
    n = nn.nunique()
    if n < 2:
        return None
    if numeric_like(s):
        if n > 20 and (n > 50 or n / len(nn) > 0.05):
            return "regression"
    if n == 2:
        return "binary_classification"
    if n <= 50:
        return "multiclass_classification"
    return None


def suggest_target(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.lower() in TARGET_HINTS:
            return c
    for c in df.columns:
        if set(re.split(r"[^a-z0-9]+", c.lower())) & TARGET_HINTS:
            return c
    return df.columns[-1]


def profile_df(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    target = suggest_target(df)
    kinds = {c: "numeric" if numeric_like(df[c]) else "categorical" for c in cols}
    feats = [c for c in cols if c != target]
    num = [c for c in feats if kinds[c] == "numeric"]
    cat = [c for c in feats if kinds[c] == "categorical"]
    preview = [
        {c: ("" if pd.isna(v) else str(v)) for c, v in row.items()}
        for row in df.head(3).to_dict("records")
    ]
    return {
        "rows": int(len(df)),
        "cols": len(cols),
        "numeric_features": len(num),
        "categorical_features": len(cat),
        "kinds": kinds,
        "numeric_columns": num[:500],
        "categorical_columns": cat[:500],
        "missing_total": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "suggested_target": target,
        "columns": [{"name": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum())} for c in cols[:500]],
        "targets": [{"name": c, "task_type": detect_task(df[c])} for c in cols[:200]],
        "preview": preview,
    }
