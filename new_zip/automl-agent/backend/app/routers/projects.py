from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter

from .. import db

router = APIRouter()
UI_STATUS = {"queued": "Queued", "running": "Running", "succeeded": "Completed", "failed": "Failed"}
FEED = {
    "queued": "Analysis queued", "running": "Model training started",
    "succeeded": "Report ready to download", "failed": "Analysis failed",
}


@router.get("/projects")
def projects():
    rows = db.all_(
        "SELECT j.id, j.project_name, j.status, j.updated_at, j.report_path, d.filename"
        " FROM jobs j JOIN datasets d ON d.id=j.dataset_id ORDER BY j.created_at DESC LIMIT 200"
    )
    return [
        {
            "job_id": r["id"], "name": r["project_name"], "dataset": r["filename"], "status": r["status"],
            "status_label": UI_STATUS.get(r["status"], r["status"]), "updated_at": db.iso(r["updated_at"]),
            "has_report": bool(r["report_path"]),
        }
        for r in rows
    ]


@router.get("/stats")
def stats():
    now = datetime.now(timezone.utc)
    m0 = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
    jobs = db.all_("SELECT created_at, updated_at, status, models, report_path, project_name FROM jobs ORDER BY updated_at DESC")
    dsets = db.all_("SELECT created_at, filename FROM datasets ORDER BY created_at DESC")

    def card(ts):
        return {"value": len(ts), "month_delta": sum(1 for t in ts if t >= m0)}

    trained = [(j["created_at"], sum(1 for m in db.jload(j["models"], []) if m.get("state") == "done")) for j in jobs]
    activity = []
    for i in range(6, -1, -1):
        d = (now - timedelta(days=i)).replace(hour=0, minute=0, second=0, microsecond=0)
        a, b = d.timestamp(), (d + timedelta(days=1)).timestamp()
        activity.append({
            "day": d.strftime("%a"), "date": d.date().isoformat(),
            "count": sum(1 for j in jobs if j["status"] == "succeeded" and a <= j["updated_at"] < b),
        })
    feed = [{"ts": j["updated_at"], "title": FEED.get(j["status"], j["status"]), "subtitle": j["project_name"]} for j in jobs[:5]]
    feed += [{"ts": d["created_at"], "title": "New dataset uploaded", "subtitle": d["filename"]} for d in dsets[:5]]
    feed.sort(key=lambda x: x["ts"], reverse=True)
    return {
        "total_analyses": card([j["created_at"] for j in jobs]),
        "datasets": card([d["created_at"] for d in dsets]),
        "models_trained": {"value": sum(n for _, n in trained), "month_delta": sum(n for t, n in trained if t >= m0)},
        "reports_generated": card([j["created_at"] for j in jobs if j["report_path"]]),
        "activity": activity,
        "activity_total": sum(a["count"] for a in activity),
        "latest": [{**f, "ts": db.iso(f["ts"])} for f in feed[:5]],
    }


@router.get("/reports")
def reports():
    rows = db.all_(
        "SELECT id, project_name, status, report_path, updated_at FROM jobs WHERE report_path IS NOT NULL ORDER BY updated_at DESC"
    )
    out = []
    for r in rows:
        p = Path(r["report_path"])
        if p.is_file():
            out.append({
                "job_id": r["id"], "name": r["project_name"], "status": r["status"],
                "size_bytes": p.stat().st_size, "created_at": db.iso(r["updated_at"]), "url": f"/api/report/{r['id']}",
            })
    return out


@router.get("/datasets")
def datasets():
    rows = db.all_("SELECT id, filename, size_bytes, meta, created_at FROM datasets ORDER BY created_at DESC")
    return [
        {
            "dataset_id": r["id"], "filename": r["filename"], "size_bytes": r["size_bytes"],
            "rows": (db.jload(r["meta"], {}) or {}).get("rows"), "cols": (db.jload(r["meta"], {}) or {}).get("cols"),
            "created_at": db.iso(r["created_at"]),
        }
        for r in rows
    ]
