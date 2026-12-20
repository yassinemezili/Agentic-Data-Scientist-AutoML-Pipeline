"""Verifies the sandbox guarantees against a real Docker daemon.
Run from the repo root after building the image:  python backend/scripts/sandbox_check.py"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agent.sandbox.runner import run_script  # noqa: E402
from app.config import DATA_DIR  # noqa: E402

NET = """import socket
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3); print("RESULT net=OPEN")
except OSError:
    print("RESULT net=BLOCKED")
"""
FS = """def w(p):
    try:
        open(p, "w").close(); return True
    except OSError:
        return False
print("RESULT root=%s data=%s output=%s" % (w("/etc/x"), w("/data/dataset.csv"), w("/output/ok.txt")))
"""
IMPORTS = "import harness, sklearn, xgboost, pandas\nprint('RESULT imports=OK')\n"
SPIN = "while True:\n    pass\n"
HOG = "b = bytearray(b'1') * (1024 ** 3)\nprint('RESULT mem=SURVIVED')\n"


def main():
    base = DATA_DIR / "jobs" / "selfcheck"
    (base / "output").mkdir(parents=True, exist_ok=True)
    (base / "output").chmod(0o777)
    ds = DATA_DIR / "uploads" / "selfcheck.csv"
    ds.parent.mkdir(parents=True, exist_ok=True)
    ds.write_text("a,b\n1,2\n")
    ctx = SimpleNamespace(id="selfcheck", dir=base, output_dir=base / "output", dataset_path=ds)

    def go(code, **kw):
        t0 = time.time()
        r = run_script(code, ctx, **kw)
        return r, round(time.time() - t0, 1)

    results = []
    r, _ = go(NET)
    results.append(("network blocked", "net=BLOCKED" in r.stdout, r.stdout.strip() or r.stderr[-200:]))
    r, _ = go(FS)
    results.append(("root/data read-only, /output writable",
                    "root=False data=False output=True" in r.stdout, r.stdout.strip() or r.stderr[-200:]))
    r, _ = go(IMPORTS)
    results.append(("image has harness + ML libs", "imports=OK" in r.stdout, r.stderr[-200:]))
    r, secs = go(SPIN, timeout_s=5)
    results.append(("timeout kills runaway code", r.timed_out, f"{secs}s"))
    r, _ = go(HOG, mem="256m")
    results.append(("memory limit enforced", "SURVIVED" not in r.stdout and not r.ok, f"exit={r.exit_code}"))

    for name, ok, info in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  [{info}]")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
