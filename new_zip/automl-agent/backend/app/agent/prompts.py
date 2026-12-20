import json

from .catalog import ESTIMATORS, family

CLEAN_ACTIONS = ["drop_column", "convert_to_numeric", "impute_median", "impute_most_frequent",
                 "one_hot_encode", "scale_standard", "handle_outliers", "drop_duplicates", "other"]

PLAN_SYSTEM = "You are a senior data scientist. Reply with ONE JSON object only: no prose, no markdown."
CODE_SYSTEM = ("You write Python 3.11 scripts with pandas, scikit-learn and xgboost. "
               "Reply with ONE python code block and nothing else.")


def plan_prompt(objective, profile, task, target, keys):
    return f"""Objective: {objective}
Target column: {target} (task: {task}). These two are fixed; repeat them unchanged.

Dataset profile (JSON):
{json.dumps(profile, separators=(',', ':'), default=str)}

Return a JSON object with exactly these keys:
{{"task_type": "{task}", "target": "{target}",
 "drop_columns": [identifiers, constant columns, leakage columns],
 "cleaning_steps": [{{"column": "<name or null>", "action": one of {CLEAN_ACTIONS}, "reason": "<max 15 words>"}}],
 "models": subset of {keys}}}

Rules: numbers stored as text need convert_to_numeric; every column with missing values needs an impute step;
categorical columns need one_hot_encode; mention drop_duplicates if duplicates > 0; keep reasons short."""


RULES = """Hard rules:
1. Read the CSV from DATA_PATH, then run df = df.replace(r"^\\s*$", np.nan, regex=True).
2. Column names come ONLY from the header constants NUMERIC_COLUMNS, CATEGORICAL_COLUMNS (features), DROP_COLUMNS and TARGET. Never type or invent a column name yourself.
3. Row-level cleaning only before the split: drop_duplicates, drop rows with a missing target, and pd.to_numeric(df[c], errors="coerce") for every c in NUMERIC_COLUMNS.
4. Never compute statistics on the whole dataset (no fillna(mean), no scaling, no get_dummies). Imputation, scaling and encoding go inside a ColumnTransformer (prevents leakage).
5. `models` is a dict whose keys are exactly MODEL_KEYS and whose values are unfitted estimators. No baseline (the harness adds it). Use class_weight="balanced" or scale_pos_weight if classes are imbalanced.
6. The last line must be: harness.run(X, y, preprocessor, models, task_type=TASK, positive_class=POSITIVE, out_dir=OUT_DIR)
7. Do not split, cross-validate, score, plot or save anything yourself. No network, no other file I/O.
8. A header already defines: import harness, DATA_PATH, OUT_DIR, TARGET, TASK, POSITIVE, MODEL_KEYS, DROP_COLUMNS, NUMERIC_COLUMNS, CATEGORICAL_COLUMNS. Do not redefine or re-import them."""


def code_prompt(plan, task):
    est = ESTIMATORS[family(task)]
    models = ",\n    ".join(f'"{k}": {est[k]}' for k in plan["models"])
    return f"""Write the body of a training script for task `{task}`.

Cleaning plan to implement:
{json.dumps(plan, indent=1)}

{RULES}

Example (copy this structure; keep the estimators shown):
```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBClassifier, XGBRegressor

df = pd.read_csv(DATA_PATH)
df = df.replace(r"^\\s*$", np.nan, regex=True).drop_duplicates()
df = df.dropna(subset=[TARGET])
for c in NUMERIC_COLUMNS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
y = df[TARGET]
X = df[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC_COLUMNS),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_COLUMNS),
])
models = {{
    {models}
}}
harness.run(X, y, preprocessor, models, task_type=TASK, positive_class=POSITIVE, out_dir=OUT_DIR)
```"""


def fix_prompt(body, error, plan, task):
    return f"""The script below failed. Return the COMPLETE corrected script body in one python code block.

{RULES}

Plan keys to keep: models={plan['models']}

--- script body ---
{body}

--- error (tail) ---
{error[-3000:]}"""
