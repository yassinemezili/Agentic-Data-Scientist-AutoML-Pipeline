"""Trusted evaluation harness baked into the sandbox image. LLM-written scripts call run()."""
import json
import math
import pickle
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
NAMES = {
    "baseline": "Baseline", "logreg": "Logistic Regression", "ridge": "Ridge Regression",
    "decision_tree": "Decision Tree", "random_forest": "Random Forest", "xgboost": "XGBoost",
    "gradient_boosting": "Gradient Boosting",
}
LOWER_BETTER = {"rmse"}


def _progress(**kw):
    print("PROGRESS " + json.dumps(kw), flush=True)


def _num(x):
    x = float(x)
    return round(x, 6) if math.isfinite(x) else None


def _same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


def _encode(y, task, positive):
    if task == "regression":
        yy = pd.to_numeric(y, errors="coerce")
        if yy.isna().any():
            raise ValueError("Target contains non-numeric values for a regression task")
        return yy.astype(float), None
    classes = sorted(y.astype(str).str.strip().unique())
    if task == "binary_classification":
        if len(classes) != 2:
            raise ValueError(f"Binary task needs exactly 2 classes, found {len(classes)}")
        if positive is None:
            positive = y.value_counts().index[-1]
        yy = y.map(lambda v: 1 if _same(v, positive) else 0).astype(int)
        if yy.nunique() != 2:
            raise ValueError(f"POSITIVE class {positive!r} not found in target")
        other = next(str(v) for v in y.unique() if not _same(v, positive))
        return yy, [other, str(positive)]
    le = LabelEncoder()
    return pd.Series(le.fit_transform(y.astype(str).str.strip()), index=y.index), [str(c) for c in le.classes_]


def _scores(pipe, X, y, task, n_classes):
    if task == "regression":
        p = pipe.predict(X)
        return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
                "r2": float(r2_score(y, p))}, p, None
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
    if n_classes == 2:
        out = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
               "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)}
        if proba is not None:
            out["roc_auc"] = roc_auc_score(y, proba[:, 1])
    else:
        out = {"accuracy": accuracy_score(y, pred),
               "precision": precision_score(y, pred, average="macro", zero_division=0),
               "recall": recall_score(y, pred, average="macro", zero_division=0),
               "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}
        if proba is not None:
            try:
                out["roc_auc_ovr"] = roc_auc_score(y, proba, multi_class="ovr", average="macro",
                                                   labels=list(range(n_classes)))
            except ValueError:
                out["roc_auc_ovr"] = float("nan")
    return {k: float(v) for k, v in out.items()}, pred, proba


def _feature_names(pipe):
    try:
        return [str(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    except Exception:
        return None


def _importance(pipe, names):
    est = pipe.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        c = np.abs(np.asarray(est.coef_, dtype=float))
        imp = c.reshape(-1, c.shape[-1]).mean(axis=0)
    else:
        return []
    names = names if names and len(names) == len(imp) else [f"f{i}" for i in range(len(imp))]
    top = np.argsort(imp)[::-1][:10]
    return [{"feature": names[i], "importance": _num(imp[i])} for i in top]


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def run(X, y, preprocessor, models, task_type, positive_class=None, out_dir="/output", cv=5,
        test_size=0.2, seed=42):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = task_type == "regression"
    models = {k: v for k, v in dict(models).items() if k != "baseline"}
    if not models:
        raise ValueError("models dict is empty")
    keep = y.notna()
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    yy, labels = _encode(y, task_type, positive_class)
    n_classes = None if reg else len(labels)
    Xtr, Xte, ytr, yte = train_test_split(X, yy, test_size=test_size, random_state=seed,
                                          stratify=None if reg else yy)
    if reg:
        folds, splitter = cv, KFold(cv, shuffle=True, random_state=seed)
    else:
        folds = min(cv, int(np.bincount(ytr).min()))
        if folds < 2:
            raise ValueError("Smallest class has too few samples for cross-validation")
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)

    base = DummyRegressor(strategy="mean") if reg else DummyClassifier(strategy="prior")
    estimators = {"baseline": base, **models}
    sel = "rmse" if reg else ("roc_auc" if n_classes == 2 else "roc_auc_ovr")
    rows, fitted = [], {}
    for key, est in estimators.items():
        name = NAMES.get(key, key)
        t0 = time.time()
        _progress(key=key, name=name, state="running", fold=0, folds=folds)
        fold_scores = []
        for i, (a, b) in enumerate(splitter.split(Xtr, ytr), 1):
            p = Pipeline([("prep", clone(preprocessor)), ("model", clone(est))]).fit(Xtr.iloc[a], ytr.iloc[a])
            fold_scores.append(_scores(p, Xtr.iloc[b], ytr.iloc[b], task_type, n_classes)[0])
            _progress(key=key, name=name, state="running", fold=i, folds=folds)
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(est))]).fit(Xtr, ytr)
        test, pred, proba = _scores(pipe, Xte, yte, task_type, n_classes)
        cvs = {m: {"mean": _num(np.nanmean([f[m] for f in fold_scores])),
                   "std": _num(np.nanstd([f[m] for f in fold_scores]))} for m in fold_scores[0]}
        fitted[key] = (pipe, pred, proba)
        rows.append({"key": key, "name": name, "cv": cvs, "test": {k: _num(v) for k, v in test.items()},
                     "fit_seconds": round(time.time() - t0, 1)})
        _progress(key=key, name=name, state="done", metric=sel, score=cvs.get(sel, {}).get("mean"))

    if any(sel not in r["cv"] or r["cv"][sel]["mean"] is None for r in rows):
        sel = "f1" if n_classes == 2 else "f1_macro"
    cand = [r for r in rows if r["key"] != "baseline"]
    pick = min if sel in LOWER_BETTER else max
    best = pick(cand, key=lambda r: r["cv"][sel]["mean"])  # chosen on CV only, never on the test set
    pipe, pred, proba = fitted[best["key"]]
    names = _feature_names(pipe)
    plots = []

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh([r["name"] for r in rows], [r["cv"][sel]["mean"] for r in rows],
            xerr=[r["cv"][sel]["std"] for r in rows], color="#4f46e5")
    ax.set_xlabel(f"CV {sel}")
    plots.append(_save(fig, out, "model_comparison.png"))

    roc = None
    if n_classes == 2 and proba is not None:
        fpr, tpr, _ = roc_curve(yte, proba[:, 1])
        idx = np.unique(np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int))
        roc = {"fpr": [_num(v) for v in fpr[idx]], "tpr": [_num(v) for v in tpr[idx]],
               "auc": _num(roc_auc_score(yte, proba[:, 1]))}
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.plot(fpr, tpr, color="#4f46e5", label=f"{best['name']} (AUC {roc['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right")
        plots.append(_save(fig, out, "roc_curve.png"))

    cm = None
    if not reg:
        cm = confusion_matrix(yte, pred, labels=list(range(n_classes)))
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm, cmap="Purples")
        ax.set_xticks(range(n_classes), labels, rotation=30, ha="right")
        ax.set_yticks(range(n_classes), labels)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plots.append(_save(fig, out, "confusion_matrix.png"))

    fi = _importance(pipe, names)
    if fi:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.barh([f["feature"] for f in fi][::-1], [f["importance"] for f in fi][::-1], color="#4f46e5")
        ax.set_xlabel("Importance")
        plots.append(_save(fig, out, "feature_importance.png"))

    with open(out / "best_model.pkl", "wb") as f:
        pickle.dump(pipe, f)
    metrics = {
        "task_type": task_type, "positive_class": None if reg else labels[-1] if n_classes == 2 else None,
        "class_labels": labels, "n_rows": int(len(X)), "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "cv_folds": folds, "threshold": 0.5, "selection_metric": sel, "best_model": best["name"],
        "best_key": best["key"], "n_features": len(names) if names else None, "models": rows,
        "confusion_matrix": None if cm is None else {"labels": labels, "matrix": cm.tolist()},
        "roc_curve": roc, "feature_importance": fi, "plots": plots,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, allow_nan=False))
    print("DONE", best["name"], flush=True)
