from ...profiling import read_csv_safe
from ..utils import build_profile

LABELS = {"binary_classification": "binary classification", "multiclass_classification": "multiclass classification",
          "regression": "regression"}


def load_profile(state, ctx):
    ctx.node_start("load_profile")
    df = read_csv_safe(ctx.dataset_path)
    prof = build_profile(df, ctx.target, ctx.task_type)
    bal = prof["target"].get("class_balance")
    if ctx.task_type != "regression" and bal is not None and len(bal) < 2:
        raise ValueError(f"Target column '{ctx.target}' has only one value in this file ({next(iter(bal), 'none')}). "
                         "Use a sample that contains every class (e.g. a random sample, not the first rows).")
    ctx.log("INSPECT", f"Loaded dataset: {prof['rows']:,} rows, {prof['columns']} columns.")
    ctx.log("INSPECT", f"Identified '{ctx.target}' as {LABELS[ctx.task_type]} target.")
    ctx.node_end("load_profile", detail=f"{prof['rows']:,} rows · {prof['columns']} columns")
    return {"profile": prof}
