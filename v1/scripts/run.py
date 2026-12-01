"""Start the local React workspace, API and worker. Ctrl+C stops this launcher."""

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2", action="store_true", help="Include the V2 custom evidence search")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host to bind")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    port = args.port if args.port is not None else int(os.environ.get("PORT", 8019 if args.v2 else 8018))
    os.chdir(ROOT)
    if not (ROOT / "v1/frontend/dist/index.html").is_file():
        raise SystemExit("Build the frontend first: npm.cmd --prefix v1/frontend run build")
    with socket.socket() as sock:
        try:
            sock.bind((args.host, port))
        except OSError:
            raise SystemExit(f"Port {port} is already in use. Check the existing app or choose --port.")

    subprocess.run([sys.executable, "-m", "alembic", "-c", "v1/backend/alembic.ini", "upgrade", "head"], check=True)
    api = "v2.app:app" if args.v2 else "backend.app.main:app"
    children = []
    try:
        # A second launcher waits on the shared worker lock and takes over when the first exits.
        children.append(subprocess.Popen([sys.executable, "-m", "backend.worker", "--standby"], cwd=ROOT))
        children.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", api, "--host", args.host, "--port", str(port)], cwd=ROOT))
        print(f"Resonance: http://127.0.0.1:{port}\nPress Ctrl+C to stop.", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        return next(child.returncode for child in children if child.returncode is not None)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    sys.exit(main())
