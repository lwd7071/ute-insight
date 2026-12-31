"""One-command local setup and run, Windows/Linux/macOS (no Test, no artifact upload)."""
from __future__ import annotations

import argparse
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

ROOT=Path(__file__).resolve().parent
VENV=ROOT/".venv"
PY=VENV/("Scripts/python.exe" if os.name=="nt" else "bin/python")
FRONT=ROOT/"frontend"
UV=shutil.which("uv")
NPM=shutil.which("npm")


def run(*cmd,cwd=ROOT,env=None):
    subprocess.run([str(x) for x in cmd],cwd=cwd,env=env,check=True)


def setup():
    if not PY.is_file():
        if UV:
            run(UV,"venv","--python","3.12",VENV)
        elif sys.version_info[:2]==(3,12):
            run(sys.executable,"-m","venv",VENV)
        else:
            raise RuntimeError("Install Python 3.12 or uv and run again.")
    run(PY,"-c","import sys; assert sys.version_info[:2]==(3,12), 'Require Python 3.12; existing .venv was not changed'")
    if UV:run(UV,"pip","install","--python",PY,"-r","requirements-data.txt","-r","backend/requirements.txt")
    else:run(PY,"-m","pip","install","-r","requirements-data.txt","-r","backend/requirements.txt")
    if not NPM:
        raise RuntimeError("Install Node.js and npm (Node 22.12+ or recommended 24).")
    node=shutil.which("node")
    if not node:raise RuntimeError("Node.js executable not found.")
    ver=subprocess.check_output([node,"-p","process.versions.node"],text=True).strip()
    major,minor=map(int,ver.split(".")[:2])
    if (major,minor)<(22,12) or major==23:
        raise RuntimeError("Install Node 22.12+ LTS or Node 24.")
    lock=hashlib.sha256((FRONT/"package-lock.json").read_bytes()).hexdigest()
    marker=FRONT/"node_modules/.ute-lock-sha256"
    if not marker.is_file() or marker.read_text()!=lock:
        run(NPM,"ci","--no-audit","--no-fund",cwd=FRONT)
        marker.write_text(lock)
    env={**os.environ,"PYTHONPATH":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    run(PY,"-m","ml.training.v5_bootstrap_demo",env=env)
    return json.loads((ROOT/"artifacts/local_runtime.json").read_text())["bundle_dir"]


def available(port):
    with socket.socket() as sock:
        try:sock.bind(("127.0.0.1",port))
        except OSError:raise RuntimeError(f"Port {port} is already in use; stop your existing server or choose another port.")


def launch(cmd,cwd,env):
    options={"start_new_session":True} if os.name!="nt" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
    return subprocess.Popen([str(x) for x in cmd],cwd=cwd,env=env,**options)


def stop(process):
    if process.poll() is not None:return
    if os.name=="nt":
        subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    else:
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:return
    try:process.wait(timeout=10)
    except subprocess.TimeoutExpired:process.kill()


def start(bundle,api_port,frontend_port):
    available(api_port);available(frontend_port)
    env={**os.environ,"PYTHONPATH":"","UTE_V5_BUNDLE_DIR":bundle,
         "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "NEXT_PUBLIC_API_BASE_URL":f"http://127.0.0.1:{api_port}/api/v1"}
    processes=[]
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        processes.append(launch([PY,"-m","uvicorn","backend.app.main:app","--host","127.0.0.1","--port",api_port],ROOT,env))
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            if processes[0].poll() is not None:raise RuntimeError("Backend exited during startup")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{api_port}/api/v1/v5/models",timeout=5) as response:
                    cat=json.load(response)
                if cat["selected_count"]==36:break
            except (OSError,ValueError):pass
            time.sleep(1)
        else:raise RuntimeError("Backend registry did not become ready")
        processes.append(launch([NPM,"run","dev","--","--host","127.0.0.1","--port",frontend_port,"--strictPort"],FRONT,env))
        print(f"Open http://localhost:{frontend_port}/playground  | API: http://localhost:{api_port}/docs",flush=True)
        print(f"Registry: {bundle} ({cat['registry_profile']}). Press Ctrl+C to stop.",flush=True)
        while all(p.poll() is None for p in processes):time.sleep(0.5)
        raise RuntimeError("One server exited.")
    except KeyboardInterrupt:pass
    finally:
        for proc in reversed(processes):stop(proc)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-only",action="store_true")
    parser.add_argument("--api-port",type=int,default=8000)
    parser.add_argument("--frontend-port",type=int,choices=(5173,3000),default=5173)
    args=parser.parse_args()
    if not args.setup_only:available(args.api_port);available(args.frontend_port)
    bundle=setup()
    if not args.setup_only:start(bundle,args.api_port,args.frontend_port)
