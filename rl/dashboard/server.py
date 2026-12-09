"""Serve the live training dashboard and JSONL metrics API.

Run from the repository root:

    python -m rl.dashboard.server --metrics rl/data/metrics/grpo.jsonl
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.js": "app.js",
    "/styles.css": "styles.css",
}


def read_jsonl(path: Path, limit: int) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A trainer may be in the middle of appending its last line.
                continue
    return rows[-limit:] if limit else rows


def read_json(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def make_handler(metrics: Path, status: Path | None, limit: int):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib API
            path = urlparse(self.path).path
            if path == "/api/metrics":
                rows = read_jsonl(metrics, limit)
                payload = {
                    "rows": rows,
                    "source": str(metrics),
                    "exists": metrics.is_file(),
                    "updated_at": metrics.stat().st_mtime if metrics.is_file() else None,
                }
                self._json(payload)
                return
            if path == "/api/status":
                payload = read_json(status)
                payload.setdefault("state", "running" if metrics.is_file() else "waiting")
                payload.setdefault("metrics", str(metrics))
                self._json(payload)
                return
            if path == "/healthz":
                self._json({"status": "ok"})
                return
            filename = STATIC_FILES.get(path)
            if filename is None:
                self.send_error(404)
                return
            target = STATIC_DIR / filename
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args) -> None:
            return

    return DashboardHandler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("rl/data/metrics/grpo.jsonl"))
    parser.add_argument("--status", type=Path, default=None,
                        help="Optional monitor_grpo status JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--limit", type=int, default=5000,
                        help="Maximum metrics rows returned to the browser; 0 means all")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.limit < 0:
        parser.error("port must be 1..65535 and limit cannot be negative")

    metrics = args.metrics.resolve()
    status = args.status.resolve() if args.status else None
    server = ThreadingHTTPServer((args.host, args.port), make_handler(metrics, status, args.limit))
    print(f"Apocalypse RL dashboard: http://{args.host}:{args.port}")
    print(f"Metrics: {metrics}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
