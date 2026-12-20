import threading
import time
from pathlib import Path

import docker
from docker.errors import DockerException, ImageNotFound

from ...config import (DATA_DIR, HOST_DATA_DIR, SANDBOX_CPUS, SANDBOX_IMAGE, SANDBOX_MEM,
                       SANDBOX_TIMEOUT_S)
from .types import RunResult

TAIL = 20_000


def _host(p: Path) -> str:
    """Translate a path under DATA_DIR into the path the Docker daemon sees."""
    return str(HOST_DATA_DIR / Path(p).resolve().relative_to(DATA_DIR))


def _clear_output(out: Path):
    for f in out.iterdir():
        if f.is_file():
            f.unlink()


def _pump(stream, sink: list, on_line=None):
    buf = b""
    for chunk in stream:
        buf += chunk
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            line = raw.decode("utf-8", "replace").rstrip("\r")
            sink.append(line)
            if on_line:
                on_line(line)
    if buf:
        line = buf.decode("utf-8", "replace")
        sink.append(line)
        if on_line:
            on_line(line)


def _tail(lines: list) -> str:
    return "\n".join(lines)[-TAIL:]


def container_kwargs(ctx, work: Path, mem: str, cpus: float) -> dict:
    return dict(
        image=SANDBOX_IMAGE,
        command=["python", "/work/train.py"],
        working_dir="/work",
        detach=True,
        network_mode="none",
        mem_limit=mem,
        memswap_limit=mem,
        nano_cpus=int(cpus * 1e9),
        pids_limit=256,
        read_only=True,
        tmpfs={"/tmp": "rw,noexec,nosuid,size=256m"},
        cap_drop=["ALL"],
        security_opt=["no-new-privileges"],
        user="65534:65534",
        environment={"OMP_NUM_THREADS": str(max(1, int(cpus))), "PYTHONUNBUFFERED": "1"},
        labels={"automl-job": ctx.id},
        volumes={
            _host(ctx.dataset_path): {"bind": "/data/dataset.csv", "mode": "ro"},
            _host(work): {"bind": "/work", "mode": "ro"},
            _host(ctx.output_dir): {"bind": "/output", "mode": "rw"},
        },
    )


def run_script(code: str, ctx, on_line=None, timeout_s: int | None = None, mem: str | None = None) -> RunResult:
    timeout_s = timeout_s or SANDBOX_TIMEOUT_S
    work = ctx.dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "train.py").write_text(code)
    _clear_output(ctx.output_dir)  # a stale metrics.json from a previous attempt must never count

    try:
        client = docker.from_env()
        client.ping()
    except DockerException as e:
        raise RuntimeError(f"Cannot reach the Docker daemon: {e}") from e
    try:
        container = client.containers.run(**container_kwargs(ctx, work, mem or SANDBOX_MEM, SANDBOX_CPUS))
    except ImageNotFound as e:
        raise RuntimeError(
            f"Sandbox image '{SANDBOX_IMAGE}' not found. Build it: docker build -t {SANDBOX_IMAGE} sandbox/") from e
    except DockerException as e:
        raise RuntimeError(f"Could not start the sandbox container: {e}") from e

    out_lines, err_lines, timed_out = [], [], False
    try:
        threads = [
            threading.Thread(target=_pump, daemon=True, args=(
                container.logs(stream=True, follow=True, stdout=True, stderr=False), out_lines, on_line)),
            threading.Thread(target=_pump, daemon=True, args=(
                container.logs(stream=True, follow=True, stdout=False, stderr=True), err_lines)),
        ]
        for t in threads:
            t.start()
        deadline = time.time() + timeout_s
        while True:
            container.reload()
            if container.status in ("exited", "dead"):
                break
            if time.time() > deadline:
                timed_out = True
                container.kill()
                break
            time.sleep(0.5)
        for t in threads:
            t.join(timeout=10)
        container.reload()
        state = container.attrs.get("State", {})
        code_ = int(state.get("ExitCode", -1))
        if state.get("OOMKilled"):
            err_lines.append(f"Killed: out of memory (limit {mem or SANDBOX_MEM}). Use smaller models.")
        return RunResult(code_, _tail(out_lines), _tail(err_lines), timed_out)
    finally:
        try:
            container.remove(force=True)
        except DockerException:
            pass
