from .. import llm, prompts
from ...jobs import MAX_RETRIES
from ..utils import extract_code, make_code


def fix_code(state, ctx):
    attempt = state.get("retries", 0) + 1
    ctx.retry(attempt, state["run"]["error"])
    ctx.node_start("fix_code")
    raw = llm.chat([{"role": "system", "content": prompts.CODE_SYSTEM},
                    {"role": "user", "content": prompts.fix_prompt(state["body"], state["run"]["error"],
                                                                   state["plan"], ctx.task_type)}], temperature=0.2)
    body = extract_code(raw)
    ctx.node_end("fix_code", detail=f"Patched code, re-running ({attempt}/{MAX_RETRIES})", finish_step=False)
    return {"body": body, "code": make_code(body, state, ctx), "retries": attempt}
