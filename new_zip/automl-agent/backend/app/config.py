import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
JOBS_DIR = DATA_DIR / "jobs"
DB_PATH = Path(os.getenv("DB_PATH", str(DATA_DIR / "app.db")))
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", "./frontend/dist"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b-instruct")
SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "automl-sandbox:latest")
SANDBOX_TIMEOUT_S = int(os.getenv("SANDBOX_TIMEOUT_S", "300"))
SANDBOX_MEM = os.getenv("SANDBOX_MEM", "2g")
SANDBOX_CPUS = float(os.getenv("SANDBOX_CPUS", "2"))

# Path of DATA_DIR as seen by the Docker daemon (differs from DATA_DIR when the backend itself runs in a container)
HOST_DATA_DIR = Path(os.getenv("HOST_DATA_DIR", str(DATA_DIR)))
