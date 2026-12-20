from pydantic import BaseModel, Field, field_validator

from .. import llm, prompts
from ..catalog import NAMES, model_keys


class Step(BaseModel):
    column: str | None = None
    action: str = "other"
    reason: str = ""

    @field_validator("action", mode="before")
    @classmethod
    def known(cls, v):
        return v if v in prompts.CLEAN_ACTIONS else "other"


class Plan(BaseModel):
    task_type: str
    target: str
    drop_columns: list[str] = Field(default_factory=list)
    cleaning_steps: list[Step] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)


REQUIRED = {"logreg", "ridge", "random_forest", "xgboost"}  # always trained, whatever the planner suggests


def default_plan(profile, task, target, keys) -> Plan:
    cols = profile["columns_info"]
    drops = [c["name"] for c in cols if c["id_like"]]
    steps = [Step(column=c, action="drop_column", reason="Identifier-like, no predictive value") for c in drops]
    if profile["duplicates"]:
        steps.append(Step(action="drop_duplicates", reason=f"{profile['duplicates']} duplicate rows"))
    for c in cols:
        if c["name"] in drops or c["name"] == target:
            continue
        if c.get("stored_as_text"):
            steps.append(Step(column=c["name"], action="convert_to_numeric", reason="Numbers stored as text"))
        if c["missing_pct"] > 0:
            a = "impute_median" if c["kind"] == "numeric" else "impute_most_frequent"
            steps.append(Step(column=c["name"], action=a, reason=f"{c['missing_pct']}% missing"))
    steps.append(Step(action="one_hot_encode", reason="Categorical columns"))
    steps.append(Step(action="scale_standard", reason="Numeric columns"))
    return Plan(task_type=task, target=target, drop_columns=drops, cleaning_steps=steps, models=keys)


def plan(state, ctx):
    ctx.node_start("plan")
    prof, keys = state["profile"], model_keys(ctx.task_type)
    msgs = [{"role": "system", "content": prompts.PLAN_SYSTEM},
            {"role": "user", "content": prompts.plan_prompt(ctx.objective, prof, ctx.task_type, ctx.target, keys)}]
    p = None
    for _ in range(2):
        raw = llm.chat(msgs, json_mode=True)
        try:
            import json
            p = Plan.model_validate(json.loads(raw))
            break
        except ValueError as e:
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Invalid: {str(e)[:300]}. Return only the corrected JSON object."}]
    if p is None:
        ctx.log("PREPARE", "Planner returned invalid JSON twice; using the rule-based plan.")
        p = default_plan(prof, ctx.task_type, ctx.target, keys)
    if p.task_type != ctx.task_type or p.target != ctx.target:
        ctx.log("PREPARE", f"Planner proposed {p.task_type}/{p.target}; keeping detected {ctx.task_type}/{ctx.target}.")
    existing = {c["name"] for c in prof["columns_info"]}
    p.cleaning_steps = [st for st in p.cleaning_steps if st.column != ctx.target]  # the label is never imputed or encoded
    p.task_type, p.target = ctx.task_type, ctx.target
    p.drop_columns = [c for c in p.drop_columns if c in existing and c != ctx.target]
    suggested = set(p.models)
    p.models = [k for k in keys if k in suggested or k in REQUIRED]
    added = [NAMES[k] for k in p.models if k not in suggested]
    if added:
        ctx.log("PREPARE", "Required models added to the planner's list: " + ", ".join(added) + ".")
    ctx.init_models([NAMES[k] for k in p.models])
    ctx.log("PREPARE", f"Plan ready: {len(p.drop_columns)} column(s) dropped, "
                       f"{len(p.cleaning_steps)} cleaning steps, {len(p.models)} models.")
    ctx.node_end("plan", detail=f"{len(p.cleaning_steps)} cleaning steps")
    return {"plan": p.model_dump()}
