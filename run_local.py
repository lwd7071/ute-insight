"""One-command local setup and run, Windows/Linux/macOS (no Test, no artifact upload)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
FRONT = ROOT / "frontend"
UV = shutil.which("uv")
NPM = shutil.which("npm")


def run(*cmd, cwd=ROOT, env=None):
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)


def environment():
    env = {
        **os.environ,
        "PYTHONPATH": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for name in ("UTE_V5_BUNDLE_DIR", "UTE_V6_SOURCE_ROOT", "UTE_V6_WORKER_URL"):
        env.pop(name, None)
    return env


def setup(*, v5=False, archive=None):
    if not PY.is_file():
        if UV:
            run(UV, "venv", "--python", "3.12", VENV)
        elif sys.version_info[:2] == (3, 12):
            run(sys.executable, "-m", "venv", VENV)
        else:
            raise RuntimeError("Install Python 3.12 or uv and run again.")
    run(
        PY,
        "-c",
        "import sys; assert sys.version_info[:2]==(3,12), 'Require Python 3.12; existing .venv was not changed'",
    )
    reqs = (
        ["-r", "requirements-data.txt", "-r", "backend/requirements.txt"]
        if v5
        else ["-r", "requirements-v6.txt"]
    )
    if UV:
        run(UV, "pip", "install", "--python", PY, *reqs)
    else:
        run(PY, "-m", "pip", "install", "--disable-pip-version-check", *reqs)
    if not NPM:
        raise RuntimeError("Install Node.js and npm (Node 22.12+ or recommended 24).")
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js executable not found.")
    ver = subprocess.check_output(
        [node, "-p", "process.versions.node"], text=True
    ).strip()
    major, minor = map(int, ver.split(".")[:2])
    if (major, minor) < (22, 12) or major == 23:
        raise RuntimeError("Install Node 22.12+ LTS or Node 24.")
    lock = hashlib.sha256((FRONT / "package-lock.json").read_bytes()).hexdigest()
    marker = FRONT / "node_modules/.ute-lock-sha256"
    if not marker.is_file() or marker.read_text() != lock:
        run(NPM, "ci", "--no-audit", "--no-fund", cwd=FRONT)
        marker.write_text(lock)
    env = environment()
    if not v5:
        from ml.team_v6 import RUNTIME

        options = ["--bundle", archive.resolve()] if archive else []
        run(PY, "-m", "ml.team_v6", *options, env=env)
        return RUNTIME
    run(PY, "-m", "ml.training.v5_bootstrap_demo", env=env)
    return json.loads((ROOT / "artifacts/local_runtime.json").read_text())["bundle_dir"]


def available(port):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise RuntimeError(
                f"Port {port} is already in use; stop your existing server or choose another port."
            )


def launch(cmd, cwd, env):
    options = (
        {"start_new_session": True}
        if os.name != "nt"
        else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    )
    return subprocess.Popen([str(x) for x in cmd], cwd=cwd, env=env, **options)


def stop(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def check_catalog(data, *, worker=False):
    from ml.team_v6 import ROSTER_SHA

    with (ROOT / "reports/team_v6_retained/live.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        expected = {r["pair"]: r["run_id"] for r in csv.DictReader(handle)}
    actual = {
        r["task_id"] + "/" + r["model_id"]: r["selected"]["run_id"]
        for r in data["items"]
    }
    if (
        data.get("test_locked") is not True
        or data.get("registry_profile") != "v6_local"
        or data.get("dataset_version") != "v6-bc07ac9143f6"
        or data.get("roster_sha256") != ROSTER_SHA
        or len(expected) != 36
        or len(data["items"]) != 36
        or actual != expected
        or (not worker and data.get("selected_count") != 36)
    ):
        raise RuntimeError(
            "Expected the frozen 36-pair V6 roster. Refusing stale or partial service."
        )


def ready(url, processes, *, v5=False, worker=False):
    deadline = time.monotonic() + 240
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError(f"A service exited while starting {url}")
        try:
            with client.open(url, timeout=8) as response:
                cat = json.load(response)
        except (OSError, ValueError):
            time.sleep(1)
            continue
        if not v5:
            check_catalog(cat, worker=worker)
        elif (
            cat.get("selected_count") != 36
            or cat.get("test_locked") is not True
            or cat.get("registry_profile") not in {"provisional", "demo_baseline"}
        ):
            raise RuntimeError("Incomplete V5 registry")
        return cat
    raise RuntimeError(f"Service not ready at {url}")


def start(bundle, api_port, frontend_port, worker_port, *, v5=False):
    env = environment()
    env["NEXT_PUBLIC_API_BASE_URL"] = f"http://127.0.0.1:{api_port}/api/v1"
    processes = []

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if v5:
            env["UTE_V5_BUNDLE_DIR"] = str(bundle)
        else:
            env.update(
                UTE_V6_SOURCE_ROOT=str(bundle),
                UTE_V6_WORKER_URL=f"http://127.0.0.1:{worker_port}",
            )
            processes.append(
                launch(
                    [PY, "-m", "ml.inference.v6_live", "--port", worker_port], ROOT, env
                )
            )
            ready(env["UTE_V6_WORKER_URL"] + "/models", processes, worker=True)
        processes.append(
            launch(
                [
                    PY,
                    "-m",
                    "uvicorn",
                    "backend.app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    api_port,
                ],
                ROOT,
                env,
            )
        )
        cat = ready(env["NEXT_PUBLIC_API_BASE_URL"] + "/v5/models", processes, v5=v5)
        processes.append(
            launch(
                [
                    NPM,
                    "run",
                    "dev",
                    "--",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    frontend_port,
                    "--strictPort",
                ],
                FRONT,
                env,
            )
        )
        print(
            f"Open http://127.0.0.1:{frontend_port}/playground  | API: http://127.0.0.1:{api_port}/docs",
            flush=True,
        )
        print(
            f"{cat['registry_profile']} | {cat['dataset_version']} | 36/36 | Test locked. Press Ctrl+C to stop.",
            flush=True,
        )
        while all(p.poll() is None for p in processes):
            time.sleep(0.5)
        raise RuntimeError("One server exited.")
    except KeyboardInterrupt:
        pass
    finally:
        for proc in reversed(processes):
            stop(proc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--v5", action="store_true", help="Explicit legacy demo, may fit V5 baselines"
    )
    mode.add_argument(
        "--v6-bundle",
        type=Path,
        help="Use a verified local release ZIP instead of GitHub",
    )
    parser.add_argument("--setup-only", action="store_true")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--worker-port", type=int, default=8014)
    parser.add_argument("--frontend-port", type=int, choices=(5173, 3000), default=5173)
    args = parser.parse_args()
    if not args.setup_only:
        ports = [args.api_port, args.frontend_port]
        if not args.v5:
            ports.append(args.worker_port)
        if len(ports) != len(set(ports)) or not all(1024 <= p <= 65535 for p in ports):
            parser.error("Choose distinct ports from 1024 to 65535")
        for port in ports:
            available(port)
    bundle = setup(v5=args.v5, archive=args.v6_bundle)
    if not args.setup_only:
        start(bundle, args.api_port, args.frontend_port, args.worker_port, v5=args.v5)


if __name__ == "__main__":
    main()
