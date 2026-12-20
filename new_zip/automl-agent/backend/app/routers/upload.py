import json
import time
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from .. import db
from ..config import MAX_UPLOAD_MB, UPLOAD_DIR
from ..profiling import profile_df, read_csv_safe

router = APIRouter()


def _analyse(path: Path) -> dict:
    df = read_csv_safe(path)
    if len(df) < 20 or df.shape[1] < 2:
        raise ValueError("Dataset needs at least 20 rows and 2 columns")
    return profile_df(df)


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if not name.lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files are accepted")
    ds_id = uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{ds_id}.csv"
    limit, size = MAX_UPLOAD_MB * 1024 * 1024, 0
    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        meta = await run_in_threadpool(_analyse, dest)
    except ValueError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, str(e))
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    db.run(
        "INSERT INTO datasets(id,filename,path,size_bytes,meta,created_at) VALUES(?,?,?,?,?,?)",
        (ds_id, name, str(dest), size, json.dumps(meta), time.time()),
    )
    return {"dataset_id": ds_id, "filename": name, "size_bytes": size, **meta}
