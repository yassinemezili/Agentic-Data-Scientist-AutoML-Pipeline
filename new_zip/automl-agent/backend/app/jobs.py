import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from . import db
from .config import JOBS_DIR

MAX_RETRIES = 3
STEPS = {
    1: "Dataset Inspection", 2: "EDA", 3: "Data Preprocessing", 4: "Feature Engineering",
    5: "Model Training", 6: "Evaluation", 7: "Best Model Selection", 8: "PDF Generation",
}
NODE_STEP = {
    "load_profile": 1, "eda": 2, "plan": 3, "codegen": 4, "sandbox_exec": 5,
    "fix_code": 5, "evaluate": 6, "report": 8,
}
_pool = ThreadPoolExecutor(max_workers=1)


def create_job(dataset_id, objective, target, task_type, project_name) -> str:
    jid = uuid4().hex[:12]
    steps = [{"step": n, "label": l, "state": "pending", "detail": None, "duration_s": None} for n, l in STEPS.items()]
    now = time.time()
    db.run(
        "INSERT INTO jobs(id,dataset_id,project_name,objective,target,task_type,status,steps,created_at,updated_at)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)",
        (jid, dataset_id, project_name, objective, target, task_type, "queued", json.dumps(steps), now, now),
    )
    out = JOBS_DIR / jid / "output"
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o777)  # sandbox user must be able to write here
    return jid


def recover():
    msg = "Server restarted while the job was active"
    for r in db.all_("SELECT id, steps FROM jobs WHERE status IN ('queued','running')"):
        steps = db.jload(r["steps"], [])
        for st in steps:
            if st["state"] == "running":
                st["state"] = "error"
        db.run("UPDATE jobs SET status='failed', error=?, steps=?, updated_at=? WHERE id=?",
               (msg, json.dumps(steps), time.time(), r["id"]))
        for ev, data in (("error", {"message": msg}), ("done", {"status": "failed", "report_url": None})):
            db.run("INSERT INTO events(job_id,event,data) VALUES(?,?,?)", (r["id"], ev, json.dumps(data)))


def submit(job_id: str):
    _pool.submit(_worker, job_id)


def _worker(job_id: str):
    ctx = JobContext(job_id)
    db.run("UPDATE jobs SET status='running', updated_at=? WHERE id=?", (time.time(), job_id))
    try:
        from .agent.graph import run_agent  # lazy: heavy deps load only when a job starts

        run_agent(ctx)
        if db.one("SELECT status FROM jobs WHERE id=?", (job_id,))["status"] == "running":
            ctx.fail("Agent finished without a final status")
    except Exception as e:  # noqa: BLE001
        (ctx.dir / "error.log").write_text(traceback.format_exc())
        ctx.fail(f"{type(e).__name__}: {e}")


class JobContext:
    """Handed to the agent. The agent never touches the DB or HTTP layer directly."""

    def __init__(self, job_id: str):
        r = db.one(
            "SELECT j.*, d.path AS dataset_path FROM jobs j JOIN datasets d ON d.id=j.dataset_id WHERE j.id=?",
            (job_id,),
        )
        self.id = job_id
        self.objective, self.target, self.task_type = r["objective"], r["target"], r["task_type"]
        self.dataset_path = Path(r["dataset_path"])
        self.dir = JOBS_DIR / job_id
        self.output_dir = self.dir / "output"
        self.eda_dir = self.dir / "eda"
        self.eda_dir.mkdir(parents=True, exist_ok=True)
        self.steps = db.jload(r["steps"], [])
        self.models = db.jload(r["models"], [])
        self.retries = 0
        self._t0 = {}

    def emit(self, event: str, data: dict):
        db.run("INSERT INTO events(job_id,event,data) VALUES(?,?,?)", (self.id, event, json.dumps(data, default=str)))

    def _save(self):
        db.run(
            "UPDATE jobs SET steps=?, models=?, retries=?, updated_at=? WHERE id=?",
            (json.dumps(self.steps), json.dumps(self.models), self.retries, time.time(), self.id),
        )

    def step(self, n: int, state: str, detail: str | None = None):
        s = self.steps[n - 1]
        if state == "running" and s["state"] != "running":
            self._t0[n] = time.time()
        if state in ("done", "error") and n in self._t0:
            s["duration_s"] = round(time.time() - self._t0[n], 1)
        s["state"] = state
        if detail is not None:
            s["detail"] = detail
        self._save()
        self.emit("step", dict(s))

    def node_start(self, node: str, detail: str | None = None):
        n = NODE_STEP[node]
        self.step(n, "running", detail)
        self.emit("node_start", {"node": node, "step": n, "label": STEPS[n], "ts": time.time()})

    def node_end(self, node: str, detail: str | None = None, ok: bool = True, finish_step: bool | None = None):
        """sandbox_exec/fix_code share step 5: the agent closes it with step(5, 'done') after success."""
        n = NODE_STEP[node]
        if finish_step is None:
            finish_step = node not in ("sandbox_exec", "fix_code")
        if finish_step:
            self.step(n, "done" if ok else "error", detail)
        elif detail:
            self.step(n, "running", detail)
        self.emit("node_end", {"node": node, "step": n, "ok": ok, "detail": detail, "ts": time.time()})

    def log(self, tag: str, message: str):
        self.emit("log", {"ts": datetime.now().strftime("%H:%M:%S"), "tag": tag, "message": message})

    def init_models(self, names: list[str]):
        self.models = [{"name": n, "state": "queued", "progress": 0.0, "detail": None} for n in names]
        self._save()
        self.emit("models", {"models": self.models})

    def model(self, name: str, state: str, progress: float | None = None, detail: str | None = None):
        m = next((m for m in self.models if m["name"] == name), None)
        if m is None:
            m = {"name": name, "state": "queued", "progress": 0.0, "detail": None}
            self.models.append(m)
        m["state"] = state
        if progress is not None:
            m["progress"] = round(progress, 2)
        if detail is not None:
            m["detail"] = detail
        self._save()
        self.emit("model", dict(m))

    def retry(self, attempt: int, traceback_tail: str):
        self.retries = attempt
        self.step(5, "running", f"Fixing code · attempt {attempt}/{MAX_RETRIES}")
        self.emit("retry", {"attempt": attempt, "max": MAX_RETRIES, "traceback_tail": traceback_tail[-1500:]})
        self.log("FIX", f"Execution failed, asking the model to fix the code (attempt {attempt}/{MAX_RETRIES})")

    def set_result(self, result: dict):
        db.run("UPDATE jobs SET result=?, updated_at=? WHERE id=?", (json.dumps(result, default=str), time.time(), self.id))

    def succeed(self, report_path: Path):
        db.run(
            "UPDATE jobs SET status='succeeded', report_path=?, updated_at=? WHERE id=?",
            (str(report_path), time.time(), self.id),
        )
        self.emit("done", {"status": "succeeded", "report_url": f"/api/report/{self.id}"})

    def fail(self, message: str, report_path: Path | None = None):
        for s in self.steps:
            if s["state"] == "running":
                self.step(s["step"], "error", message[:200])
        db.run(
            "UPDATE jobs SET status='failed', error=?, report_path=COALESCE(?, report_path), updated_at=? WHERE id=?",
            (message, str(report_path) if report_path else None, time.time(), self.id),
        )
        self.emit("error", {"message": message})
        self.emit("done", {"status": "failed", "report_url": f"/api/report/{self.id}" if report_path else None})
