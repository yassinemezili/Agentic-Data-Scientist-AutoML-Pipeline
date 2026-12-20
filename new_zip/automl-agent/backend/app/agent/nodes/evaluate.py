import json
import math

from ...jobs import MAX_RETRIES
from ..catalog import LOWER_BETTER

REQ = {"regression": {"rmse", "mae", "r2"},
       "binary_classification": {"accuracy", "precision", "recall", "f1"},
       "multiclass_classification": {"accuracy", "precision", "recall", "f1_macro"}}


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def validate(m, task, out_dir) -> str | None:
    if not isinstance(m, dict) or not isinstance(m.get("models"), list) or len(m["models"]) < 2:
        return "metrics.json must contain at least a baseline and one model"
    sel = m.get("selection_metric")
    for r in m["models"]:
        for k in ("key", "name", "cv", "test"):
            if k not in r:
                return f"model entry missing '{k}'"
        miss = REQ[task] - set(r["test"])
        if miss:
            return f"{r['name']}: missing test metrics {sorted(miss)}"
        if not all(_finite(v) for v in r["test"].values()):
            return f"{r['name']}: non-finite test metric"
        if sel not in r["cv"] or not _finite(r["cv"][sel].get("mean")):
            return f"{r['name']}: missing CV metric '{sel}'"
    if m.get("best_model") not in {r["name"] for r in m["models"]}:
        return "best_model is not one of the trained models"
    pkl = out_dir / "best_model.pkl"
    if not pkl.is_file() or pkl.stat().st_size == 0:
        return "best_model.pkl is missing"
    return None


def _bad(ctx, state, msg):
    final = state.get("retries", 0) >= MAX_RETRIES
    ctx.log("EVALUATE", f"Invalid results: {msg}")
    ctx.node_end("evaluate", detail=msg[:120], ok=False, finish_step=final)
    return {"run": {"ok": False, "error": f"Evaluation check failed: {msg}"}}


def evaluate(state, ctx):
    ctx.node_start("evaluate", detail="Cross-validation & metrics")
    try:
        m = json.loads((ctx.output_dir / "metrics.json").read_text())
    except (OSError, ValueError) as e:
        return _bad(ctx, state, f"metrics.json unreadable: {e}")
    err = validate(m, ctx.task_type, ctx.output_dir)
    if err:
        return _bad(ctx, state, err)

    sel, notes = m["selection_metric"], []
    cand = [r for r in m["models"] if r["key"] != "baseline"]
    pick = min if sel in LOWER_BETTER else max
    best = pick(cand, key=lambda r: r["cv"][sel]["mean"])
    if best["name"] != m["best_model"]:
        notes.append(f"Harness chose {m['best_model']} but re-ranking by CV {sel} gives {best['name']}; using the latter.")
        ctx.log("EVALUATE", notes[-1])
        m["best_model"], m["best_key"] = best["name"], best["key"]
    base = next(r for r in m["models"] if r["key"] == "baseline")
    score, bscore = best["cv"][sel]["mean"], base["cv"][sel]["mean"]

    lims = ["Single 80/20 train/test split (seed 42) with 5-fold CV on the training set; no extensive hyperparameter search."]
    prof, plan = state["profile"], state["plan"]
    if m["n_rows"] < 1000:
        lims.append(f"Small dataset ({m['n_rows']} rows): estimates have high variance.")
    if state["eda"].get("imbalance"):
        lims.append("Imbalanced target: accuracy can be misleading; the decision threshold is fixed at 0.50.")
    beats = (score < 0.95 * bscore) if sel in LOWER_BETTER else (score < bscore + 0.02)
    if beats:
        lims.append(f"The best model barely improves on the baseline (CV {sel}: {score:.3f} vs {bscore:.3f}).")
    std = best["cv"][sel]["std"] or 0
    if std > (0.1 * abs(score) if sel in LOWER_BETTER else 0.03):
        lims.append("Scores vary noticeably across CV folds; the ranking may be unstable.")
    if plan["drop_columns"]:
        lims.append("Columns dropped by the plan: " + ", ".join(plan["drop_columns"]) + ".")
    if prof["missing_total"]:
        lims.append("Missing values were imputed inside the pipeline (median / most frequent); imputation can add bias.")
    for n in notes:
        lims.append(n)

    ctx.step(4, "done", f"{m['n_features']} features prepared" if m.get("n_features") else None)
    ctx.log("EVALUATE", f"Evaluated {len(cand)} models on a held-out test set of {m['n_test']} rows.")
    ctx.node_end("evaluate", detail="Metrics validated")
    ctx.step(7, "running", "Ranking models")
    ctx.log("EVALUATE", f"Best model: {best['name']} (CV {sel}: {score:.3f}).")
    ctx.step(7, "done", f"{best['name']} · {sel} {score:.3f}")

    ctx.set_result({
        "task_type": ctx.task_type, "target": ctx.target, "objective": ctx.objective,
        "eda": state["eda"], "cleaning": plan["cleaning_steps"], "drop_columns": plan["drop_columns"],
        "models": m, "limitations": lims,
    })
    return {"metrics": m, "limitations": lims, "run": {"ok": True, "error": None}}
