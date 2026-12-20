import json

from ..utils import last_line, static_check


def _on_line(ctx, line: str):
    if not line.startswith("PROGRESS "):
        return
    try:
        p = json.loads(line[9:])
    except ValueError:
        return
    if p.get("key") == "baseline":  # reference row only, not shown in the 5 progress bars
        return
    name = p.get("name") or p.get("key")
    if p.get("state") == "done":
        ctx.model(name, "done", 1.0, "Completed")
        score = p.get("score")
        if isinstance(score, (int, float)):
            ctx.log("TRAIN", f"{name} finished. CV {p.get('metric')}: {score:.3f}.")
    else:
        fold, folds = p.get("fold", 0), p.get("folds") or 1
        ctx.model(name, "running", fold / folds, f"Training · fold {fold}/{folds}")


def sandbox_exec(state, ctx):
    ctx.node_start("sandbox_exec", detail="Running in sandbox")
    err = static_check(state["code"])
    if err is None:
        try:
            from ..sandbox.runner import run_script  # Phase 4
        except ImportError as e:
            raise RuntimeError("Docker sandbox runner is not installed (Phase 4)") from e
        res = run_script(state["code"], ctx, on_line=lambda l: _on_line(ctx, l))
        if res.timed_out:
            err = "Execution timed out. Reduce model cost (fewer trees, smaller depth)."
        elif not res.ok:
            err = (res.stderr or res.stdout)[-3000:] or f"Exit code {res.exit_code}"
        elif not (ctx.output_dir / "metrics.json").is_file():
            err = "Script finished but /output/metrics.json was not written (harness.run not reached?)."
    if err:
        ctx.log("TRAIN", f"Execution failed: {last_line(err)}")
        ctx.node_end("sandbox_exec", ok=False, finish_step=False)
        return {"run": {"ok": False, "error": err}}
    ctx.step(5, "done", "Models trained")
    ctx.node_end("sandbox_exec", finish_step=False)
    return {"run": {"ok": True, "error": None}}
