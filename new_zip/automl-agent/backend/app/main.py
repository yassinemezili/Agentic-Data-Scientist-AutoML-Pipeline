from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import db, jobs
from .config import CORS_ORIGINS, FRONTEND_DIR, JOBS_DIR, UPLOAD_DIR
from .routers import projects, run, upload


@asynccontextmanager
async def lifespan(app: FastAPI):
    for d in (UPLOAD_DIR, JOBS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    db.init()
    jobs.recover()
    yield


app = FastAPI(title="AutoML Agent", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
for r in (upload.router, run.router, projects.router):
    app.include_router(r, prefix="/api")


@app.get("/api/health")
def health():
    return {"ok": True}


class SPA(StaticFiles):
    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            if e.status_code == 404:
                return await super().get_response("index.html", scope)
            raise


if FRONTEND_DIR.is_dir():
    app.mount("/", SPA(directory=FRONTEND_DIR, html=True), name="spa")
