from .. import llm, prompts
from ..utils import extract_code, make_code


def codegen(state, ctx):
    ctx.node_start("codegen")
    raw = llm.chat([{"role": "system", "content": prompts.CODE_SYSTEM},
                    {"role": "user", "content": prompts.code_prompt(state["plan"], ctx.task_type)}], temperature=0.2)
    body = extract_code(raw)
    ctx.log("FEATURE", f"Generated training script ({len(body.splitlines())} lines).")
    ctx.node_end("codegen", detail="Training script drafted")
    return {"body": body, "code": make_code(body, state, ctx), "retries": 0}
