import asyncio
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

from .. import db, jobs
from ..config import JOBS_DIR
from ..schemas import RunRequest

router = APIRouter()
ID_RE = re.compile(r"^[0-9a-f]{12}$")
FILE_RE = re.compile(r"^[\w.\-]+\.png$")


def _job(job_id: str):
    r = db.one("SELECT * FROM jobs WHERE id=?", (job_id,)) if ID_RE.match(job_id) else None
    if not r:
        raise HTTPException(404, "Unknown job_id")
    return r


@router.post("/run")
def run(req: RunRequest):
    ds = db.one("SELECT * FROM datasets WHERE id=?", (req.dataset_id,))
    if not ds:
        raise HTTPException(404, "Unknown dataset_id")
    meta = db.jload(ds["meta"], {})
    targets = {t["name"]: t["task_type"] for t in meta.get("targets", [])}
    target = req.target or meta.get("suggested_target")
    if target not in targets:
        raise HTTPException(422, f"Unknown target column: {target}")
    detected = targets[target]
    if not detected:
        raise HTTPException(422, f"Column '{target}' is not suitable as a target (one value only, or too many distinct values)")
    task = detected if req.task_type == "auto" else req.task_type
    name = req.project_name or req.objective[:60]
    jid = jobs.create_job(req.dataset_id, req.objective, target, task, name)
    jobs.submit(jid)
    return {"job_id": jid, "target": target, "task_type": task}


@router.get("/status/{job_id}")
def status(job_id: str):
    r = _job(job_id)
    steps = db.jload(r["steps"], [])
    return {
        "job_id": r["id"],
        "status": r["status"],
        "project_name": r["project_name"],
        "objective": r["objective"],
        "target": r["target"],
        "task_type": r["task_type"],
        "current_step": next((s["step"] for s in steps if s["state"] == "running"), None),
        "steps_done": sum(1 for s in steps if s["state"] == "done"),
        "steps": steps,
        "models": db.jload(r["models"], []),
        "retries": r["retries"],
        "max_retries": jobs.MAX_RETRIES,
        "error": r["error"],
        "has_report": bool(r["report_path"]),
        "created_at": db.iso(r["created_at"]),
        "updated_at": db.iso(r["updated_at"]),
    }


@router.get("/events/{job_id}")
async def events(job_id: str, request: Request):
    _job(job_id)
    last = int(request.headers.get("last-event-id") or request.query_params.get("last_id") or 0)

    async def gen():
        nonlocal last
        idle = 0
        while not await request.is_disconnected():
            rows = await run_in_threadpool(
                db.all_, "SELECT id,event,data FROM events WHERE job_id=? AND id>? ORDER BY id LIMIT 200", (job_id, last)
            )
            for r in rows:
                last = r["id"]
                yield f"id: {r['id']}\nevent: {r['event']}\ndata: {r['data']}\n\n"
                if r["event"] == "done":
                    return
            idle = 0 if rows else idle + 1
            if idle and idle % 30 == 0:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(
        gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


def _result(job_id: str) -> dict:
    res = db.jload(_job(job_id)["result"], None)
    if not res:
        raise HTTPException(404, "No results yet")
    return res


@router.get("/results/{job_id}")
def results(job_id: str):
    return _result(job_id)


@router.get("/results/{job_id}/eda")
def results_eda(job_id: str):
    r = _result(job_id).get("eda")
    if r is None:
        raise HTTPException(404, "EDA not available")
    return r


@router.get("/results/{job_id}/models")
def results_models(job_id: str):
    r = _result(job_id).get("models")
    if r is None:
        raise HTTPException(404, "Model results not available")
    return r


@router.get("/artifacts/{job_id}/{name}")
def artifact(job_id: str, name: str):
    _job(job_id)
    if not FILE_RE.match(name):
        raise HTTPException(400, "Invalid file name")
    for sub in ("eda", "output"):
        p = JOBS_DIR / job_id / sub / name
        if p.is_file():
            return FileResponse(p, media_type="image/png")
    raise HTTPException(404, "Artifact not found")


@router.get("/report/{job_id}")
def report(job_id: str, download: bool = False):
    r = _job(job_id)
    if not r["report_path"] or not Path(r["report_path"]).is_file():
        raise HTTPException(409 if r["status"] in ("queued", "running") else 404, "Report not available")
    fname = re.sub(r"[^\w\-]+", "_", r["project_name"] or "report")
    return FileResponse(
        r["report_path"],
        media_type="application/pdf",
        filename=f"{fname}.pdf",
        content_disposition_type="attachment" if download else "inline",
    )
