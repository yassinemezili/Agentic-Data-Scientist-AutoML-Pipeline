from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    profile: dict
    eda: dict
    plan: dict
    body: str
    code: str
    run: dict  # {"ok": bool, "error": str | None}
    retries: int
    metrics: dict
    limitations: list
    notes: list
