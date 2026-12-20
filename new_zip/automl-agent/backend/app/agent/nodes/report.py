from ...jobs import MAX_RETRIES
from ..report.pdf import build_report
from ..utils import last_line


def report(state, ctx):
    failed = not state.get("run", {}).get("ok")
    ctx.node_start("report")
    if failed:
        ctx.set_result({"task_type": ctx.task_type, "target": ctx.target, "objective": ctx.objective,
                        "eda": state.get("eda"), "cleaning": state.get("plan", {}).get("cleaning_steps", [])})
    try:
        path = build_report(ctx, {**state, "failed": failed})
    except Exception as e:  # noqa: BLE001
        ctx.node_end("report", detail=str(e)[:120], ok=False)
        ctx.fail(f"Report generation failed: {e}")
        return {}
    ctx.node_end("report", detail="report.pdf")
    if failed:
        ctx.fail(f"Code still failing after {MAX_RETRIES} fix attempts: {last_line(state['run']['error'])}",
                 report_path=path)
    else:
        ctx.log("REPORT", "PDF report generated.")
        ctx.succeed(path)
    return {}
