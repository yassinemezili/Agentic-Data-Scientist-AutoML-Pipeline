import ast
import re

import pandas as pd

from ..profiling import numeric_like

POS_TOKENS = {"yes", "y", "true", "1", "1.0", "positive", "churn", "churned", "default", "fraud"}
BANNED_MODULES = {"subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib", "ctypes",
                  "multiprocessing", "shutil", "importlib"}
BANNED_CALLS = {"exec", "eval", "__import__", "compile"}


def native(v):
    return v.item() if hasattr(v, "item") else v


def same(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


def positive_class(s: pd.Series):
    vc = s.dropna().value_counts()
    if len(vc) != 2:
        return None
    for v in vc.index:
        if str(v).strip().lower() in POS_TOKENS:
            return native(v)
    return native(vc.index[-1])  # minority class


def build_profile(df: pd.DataFrame, target: str, task: str) -> dict:
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        nu = int(nn.nunique())
        num = numeric_like(s)
        d = {"name": c, "dtype": str(s.dtype), "kind": "numeric" if num else "categorical", "unique": nu,
             "missing_pct": round(100 * (1 - len(nn) / n), 2) if n else 0,
             "samples": [str(x) for x in nn.drop_duplicates().head(3)]}
        if num:
            x = pd.to_numeric(nn.astype(str).str.strip(), errors="coerce").dropna()
            if len(x):
                d.update(min=float(x.min()), max=float(x.max()), mean=round(float(x.mean()), 3))
            d["stored_as_text"] = not pd.api.types.is_numeric_dtype(s)
        d["id_like"] = bool(c != target and len(nn) and nu >= 0.95 * len(nn)
                            and (not num or "id" in re.split(r"[^a-z0-9]+", c.lower())))
        cols.append(d)
    t = df[target]
    tinfo = {"name": target, "task_type": task, "positive_class": None, "class_balance": None}
    if task == "regression":
        x = pd.to_numeric(t, errors="coerce")
        tinfo.update(mean=float(x.mean()), std=float(x.std()), min=float(x.min()), max=float(x.max()))
    else:
        vc = t.dropna().astype(str).value_counts(normalize=True).head(10)
        tinfo["class_balance"] = {k: round(float(v), 4) for k, v in vc.items()}
        if task == "binary_classification":
            tinfo["positive_class"] = positive_class(t)
    return {"rows": n, "columns": len(cols), "duplicates": int(df.duplicated().sum()),
            "missing_total": int(df.isna().sum().sum()), "columns_info": cols[:60],
            "truncated": len(cols) > 60, "target": tinfo}


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def static_check(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else (
            [n.module or ""] if isinstance(n, ast.ImportFrom) else [])
        for m in mods:
            if m.split(".")[0] in BANNED_MODULES:
                return f"Forbidden import: {m}"
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in BANNED_CALLS:
                return f"Forbidden call: {f.id}()"
            if isinstance(f, ast.Attribute) and f.attr in {"system", "popen"}:
                return f"Forbidden call: .{f.attr}()"
    if "harness.run(" not in code:
        return "The script must finish with harness.run(X, y, preprocessor, models, ...)"
    return None


def make_code(body: str, state: dict, ctx) -> str:
    prof, plan = state["profile"], state["plan"]
    pos = prof["target"].get("positive_class")
    skip = set(plan["drop_columns"]) | {ctx.target}
    feats = [c for c in prof["columns_info"] if c["name"] not in skip]
    num = [c["name"] for c in feats if c["kind"] == "numeric"]
    cat = [c["name"] for c in feats if c["kind"] != "numeric"]
    header = (
        "import harness\n"
        f"DATA_PATH = '/data/dataset.csv'\nOUT_DIR = '/output'\nTARGET = {ctx.target!r}\n"
        f"TASK = {ctx.task_type!r}\nPOSITIVE = {None if pos is None else str(pos)!r}\n"
        f"MODEL_KEYS = {plan['models']!r}\nDROP_COLUMNS = {plan['drop_columns']!r}\n"
        f"NUMERIC_COLUMNS = {num!r}\nCATEGORICAL_COLUMNS = {cat!r}\n\n"
    )
    return header + body + "\n"


def last_line(err: str | None) -> str:
    lines = [l for l in (err or "").strip().splitlines() if l.strip()]
    return lines[-1][:300] if lines else "unknown error"
