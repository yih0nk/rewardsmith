"""One command for a laptop: the board with recorded GPU runs, and fake training for new tasks.

    python -m rewardsmith.demo          # then open http://localhost:8000

Runs the server and a worker with the fake simulator and fake LLM (no GPU, no API
key), in its own home so it never touches real runs.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="don't open the board in a browser")
    args = parser.parse_args()

    os.environ["REWARDSMITH_FAKE_SIM"] = os.environ["REWARDSMITH_FAKE_LLM"] = "1"
    os.environ.setdefault("REWARDSMITH_HOME", str(Path(".rewardsmith") / "demo"))
    os.environ.setdefault("REWARDSMITH_FAKE_PACE", "20")  # seconds a fake candidate "trains", so the live board shows

    from . import config, db, samples

    if not (Path(__file__).resolve().parent.parent / "web" / "dist" / "index.html").is_file():
        sys.exit("The board isn't built yet. Run: (cd web && npm ci && npm run build), or use scripts/demo.sh")
    settings = config.load()
    added = samples.install(db.connect(settings.db_path), settings.artifacts_dir)
    if added:
        print(f"Loaded {added} recorded runs into {settings.db_path}")

    import uvicorn

    url = f"http://localhost:{args.port}"
    worker = subprocess.Popen([sys.executable, "-m", "rewardsmith.orchestrator"])

    def stop(*_: object) -> None:  # uvicorn re-raises SIGTERM once it has shut down
        worker.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        print(f"Rewardsmith demo on {url} (Ctrl+C to stop)")
        if not args.no_browser:
            threading.Timer(1.0, webbrowser.open, [url]).start()
        uvicorn.run("rewardsmith.server:app", host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        worker.terminate()


if __name__ == "__main__":
    main()
