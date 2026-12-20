import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ...profiling import read_csv_safe
from ..utils import same


def _save(fig, ctx, name):
    fig.tight_layout()
    fig.savefig(ctx.eda_dir / name, dpi=130)
    plt.close(fig)
    return name


def eda(state, ctx):
    ctx.node_start("eda")
    df = read_csv_safe(ctx.dataset_path)
    prof, t, task = state["profile"], ctx.target, ctx.task_type
    n = len(df)
    pos = prof["target"].get("positive_class")
    num_cols = [c["name"] for c in prof["columns_info"] if c["kind"] == "numeric" and c["name"] != t][:12]
    nd = df[num_cols].apply(pd.to_numeric, errors="coerce")

    stats = {"rows": n, "columns": df.shape[1], "missing_values": prof["missing_total"],
             "missing_pct": round(100 * prof["missing_total"] / max(n * df.shape[1], 1), 2),
             "duplicate_rows": prof["duplicates"]}
    imbalance = False
    if task == "binary_classification":
        rate = float(df[t].map(lambda v: same(v, pos)).where(df[t].notna()).dropna().mean())
        stats["target_rate"] = round(100 * rate, 2)
        imbalance = min(rate, 1 - rate) < 0.3
    elif task == "regression":
        stats["target_mean"] = prof["target"]["mean"]
    else:
        stats["n_classes"] = int(df[t].nunique())

    summary = [{"feature": c, "mean": _r(nd[c].mean()), "std": _r(nd[c].std()), "min": _r(nd[c].min()),
                "median": _r(nd[c].median()), "max": _r(nd[c].max())} for c in num_cols]
    miss = df.isna().sum().sort_values(ascending=False)
    missing = [{"column": c, "count": int(v), "pct": round(100 * v / max(n, 1), 2)} for c, v in miss.head(10).items() if v]

    corr_df = nd.copy()
    if task == "regression":
        corr_df[t] = pd.to_numeric(df[t], errors="coerce")
    elif task == "binary_classification":
        corr_df[t] = df[t].map(lambda v: float(same(v, pos))).where(df[t].notna())
    corr = corr_df.corr() if corr_df.shape[1] > 1 else None
    correlation = None if corr is None else {
        "labels": list(corr.columns),
        "matrix": [[None if pd.isna(v) else round(float(v), 3) for v in row] for row in corr.values]}

    charts = {}
    try:
        fig, ax = plt.subplots(figsize=(5, 3.4))
        if task == "regression":
            ax.hist(pd.to_numeric(df[t], errors="coerce").dropna(), bins=30, color="#4f46e5")
        else:
            vc = df[t].astype(str).value_counts().head(10)
            ax.bar(vc.index, vc.values, color="#4f46e5")
        ax.set_title(f"Target: {t}")
        charts["target_distribution"] = _save(fig, ctx, "target_distribution.png")
        if num_cols:
            cols = num_cols[:6]
            fig, axes = plt.subplots(2, 3, figsize=(9, 5))
            for ax, c in zip(axes.ravel(), cols):
                ax.hist(nd[c].dropna(), bins=25, color="#4f46e5")
                ax.set_title(c, fontsize=9)
            for ax in axes.ravel()[len(cols):]:
                ax.axis("off")
            charts["feature_distributions"] = _save(fig, ctx, "feature_distributions.png")
        if missing:
            fig, ax = plt.subplots(figsize=(5, 3.4))
            ax.barh([m["column"] for m in missing][::-1], [m["pct"] for m in missing][::-1], color="#f59e0b")
            ax.set_xlabel("% missing")
            charts["missing_values"] = _save(fig, ctx, "missing_values.png")
        if correlation:
            fig, ax = plt.subplots(figsize=(5.2, 4.4))
            im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
            fig.colorbar(im)
            charts["correlation"] = _save(fig, ctx, "correlation.png")
    except Exception as e:  # charts must never kill the run
        ctx.log("EXPLORE", f"Chart generation partly failed: {type(e).__name__}: {e}")

    if task == "binary_classification":
        ctx.log("EXPLORE", f"{t} rate: {stats['target_rate']}%." + (" Class imbalance detected." if imbalance else ""))
    ctx.log("EXPLORE", f"Computed distributions, correlations and missing values ({len(charts)} charts).")
    ctx.node_end("eda", detail=f"{len(charts)} charts generated")
    return {"eda": {"stats": stats, "numeric_summary": summary, "missing_by_column": missing,
                    "correlation": correlation, "charts": charts, "imbalance": imbalance}}


def _r(x):
    return None if pd.isna(x) else round(float(x), 3)
