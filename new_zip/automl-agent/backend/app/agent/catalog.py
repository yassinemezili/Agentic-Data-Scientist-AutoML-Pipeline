NAMES = {  # keep identical to sandbox/harness.py
    "baseline": "Baseline", "logreg": "Logistic Regression", "ridge": "Ridge Regression",
    "decision_tree": "Decision Tree", "random_forest": "Random Forest", "xgboost": "XGBoost",
    "gradient_boosting": "Gradient Boosting",
}
LOWER_BETTER = {"rmse"}

ESTIMATORS = {
    "classification": {
        "logreg": "LogisticRegression(max_iter=1000)",
        "decision_tree": "DecisionTreeClassifier(max_depth=6, random_state=42)",
        "random_forest": "RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=42)",
        "xgboost": "XGBClassifier(n_estimators=200, eval_metric='logloss', n_jobs=2, random_state=42)",
        "gradient_boosting": "GradientBoostingClassifier(random_state=42)",
    },
    "regression": {
        "ridge": "Ridge()",
        "decision_tree": "DecisionTreeRegressor(max_depth=6, random_state=42)",
        "random_forest": "RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=42)",
        "xgboost": "XGBRegressor(n_estimators=200, n_jobs=2, random_state=42)",
        "gradient_boosting": "GradientBoostingRegressor(random_state=42)",
    },
}


def family(task: str) -> str:
    return "regression" if task == "regression" else "classification"


def model_keys(task: str) -> list[str]:
    return list(ESTIMATORS[family(task)])


def selection_metric(task: str) -> str:
    return "rmse" if task == "regression" else ("roc_auc" if task == "binary_classification" else "roc_auc_ovr")
