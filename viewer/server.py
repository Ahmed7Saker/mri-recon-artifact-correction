"""The viewer's web server: static files, the study's results and the live scans, for this computer only."""
import json
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote, urlsplit

from mrisim import designs
from mrisim.config import CFG
from viewer import engine, results
from viewer.jobs import BatchJob

STATIC = Path(__file__).resolve().parent / "static"
FOLDERS = {"static": STATIC, "files/outputs": results.SOURCES["outputs"], "files/results": results.SOURCES["results"]}
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
         ".js": "text/javascript; charset=utf-8", ".png": "image/png"}
JOB = BatchJob()


class NotFound(Exception):
    """Answered with status 404."""


def status(_):
    sequences = sorted({*results.sequences(), *(f"{name}.seq" for name in designs.NAMES)})
    config = {"fov": CFG.fov, "matrix": CFG.N, "max_grad": CFG.max_grad, "max_slew": CFG.max_slew}
    return {"device": engine.device_info(), "config": {**config, "sequences": sequences}, "job": JOB.snapshot()}


def start_job(request):
    JOB.start(request.get("target"), bool(request.get("quick")))
    return JOB.snapshot()


def stop_job(_):
    JOB.stop()
    return JOB.snapshot()


GET = {"/api/status": status, "/api/results": lambda _: results.load(), "/api/phantom": lambda _: engine.phantom_page(),
       "/api/job": lambda _: JOB.snapshot()}
POST = {"/api/scan": lambda request: engine.run(request, refresh=bool(request.get("refresh"))),
        "/api/custom_scan": engine.run_custom, "/api/job/start": start_job, "/api/job/stop": stop_job}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        """Keep the terminal quiet."""

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def _get(self):
        path = unquote(urlsplit(self.path).path)
        if path in GET:
            return self._send_json(GET[path](None))
        if path.startswith("/api/seq/"):
            name = path.removeprefix("/api/seq/")
            file = engine.sequence_file(name)
            if file is None:
                raise NotFound(f"no sequence {name}")
            return self._send_json({"name": name, "text": file.read_text(encoding="utf-8")})
        return self._send_file("/static/index.html" if path == "/" else path)

    def _post(self):
        path = urlsplit(self.path).path
        if path not in POST:
            raise NotFound(f"no page {path}")
        # Browsers cannot send JSON to another origin without asking first, so this keeps other websites out.
        if self.headers.get_content_type() != "application/json":
            raise ValueError("expected a JSON request")
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
        self._send_json(POST[path](request))

    def _answer(self, handle):
        """Run a handler, and turn its errors into a JSON answer the page can show."""
        try:
            if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
                raise ValueError("the viewer only answers requests to this computer")
            handle()
        except ConnectionError:
            pass                                                         # the browser closed the page
        except NotFound as error:
            self._send_json({"error": str(error)}, 404)
        except (ValueError, RuntimeError) as error:
            self._send_json({"error": str(error)}, 400)
        except ModuleNotFoundError as error:
            self._send_json({"error": f"{error}. Run: python -m pip install -r requirements.txt"}, 500)
        except Exception as error:
            traceback.print_exc()
            self._send_json({"error": f"{type(error).__name__}: {error}"}, 500)

    def _send_file(self, path):
        for prefix, folder in FOLDERS.items():
            if path.startswith(f"/{prefix}/"):
                file = (folder / path.removeprefix(f"/{prefix}/")).resolve()
                if file.is_relative_to(folder) and file.is_file() and file.suffix in TYPES:
                    return self._send(file.read_bytes(), TYPES[file.suffix])
        raise NotFound(f"no page {path}")

    def _send_json(self, data, status_code=200):
        self._send(json.dumps(data).encode(), "application/json; charset=utf-8", status_code)

    def _send(self, body, content_type, status_code=200):
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)
