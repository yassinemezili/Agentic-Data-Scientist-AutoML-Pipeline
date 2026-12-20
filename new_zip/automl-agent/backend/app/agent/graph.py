from langgraph.graph import END, StateGraph

from ..jobs import MAX_RETRIES, JobContext
from .nodes.codegen import codegen
from .nodes.eda import eda
from .nodes.evaluate import evaluate
from .nodes.fix_code import fix_code
from .nodes.load_profile import load_profile
from .nodes.plan import plan
from .nodes.report import report
from .nodes.sandbox_exec import sandbox_exec
from .state import AgentState

NODES = {"load_profile": load_profile, "eda": eda, "plan": plan, "codegen": codegen,
         "sandbox_exec": sandbox_exec, "fix_code": fix_code, "evaluate": evaluate, "report": report}


def _route(ok_target):
    def route(state):
        if state["run"]["ok"]:
            return ok_target
        return "fix_code" if state.get("retries", 0) < MAX_RETRIES else "report"
    return route


def build_graph(ctx: JobContext):
    g = StateGraph(AgentState)
    for name, fn in NODES.items():
        g.add_node(name, lambda s, fn=fn: fn(s, ctx))
    g.set_entry_point("load_profile")
    for a, b in [("load_profile", "eda"), ("eda", "plan"), ("plan", "codegen"), ("codegen", "sandbox_exec"),
                 ("fix_code", "sandbox_exec"), ("report", END)]:
        g.add_edge(a, b)
    g.add_conditional_edges("sandbox_exec", _route("evaluate"), ["evaluate", "fix_code", "report"])
    g.add_conditional_edges("evaluate", _route("report"), ["report", "fix_code"])
    return g.compile()


def run_agent(ctx: JobContext) -> None:
    build_graph(ctx).invoke({"retries": 0}, {"recursion_limit": 40})
