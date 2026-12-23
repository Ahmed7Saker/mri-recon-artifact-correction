"""The viewer's web server: its pages, the result files, and what it refuses. No scan is simulated."""
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

from viewer.results import STEPS
from viewer.server import Handler


@pytest.fixture(scope="module")
def ask():
    """ask(path, body) sends a request to a server on a free port and returns (status, content type, bytes)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(path, body=None, **headers):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        method, data = ("GET", None) if body is None else ("POST", json.dumps(body))
        connection.request(method, path, data, {"Content-Type": "application/json", **headers})
        response = connection.getresponse()
        return response.status, response.headers.get_content_type(), response.read()

    yield send
    server.shutdown()
    server.server_close()


def test_page_and_its_files(ask):
    assert ask("/")[:2] == (200, "text/html")
    assert ask("/static/style.css")[:2] == (200, "text/css")
    assert ask("/static/js/main.js")[:2] == (200, "text/javascript")


def test_results_of_every_step(ask):
    steps = json.loads(ask("/api/results")[2])["steps"]
    assert set(steps) == set(STEPS)
    for step in steps.values():
        assert step["rows"] and step["images"]
        assert ask(step["images"][0]["url"])[:2] == (200, "image/png")


def test_sequence_files(ask):
    assert json.loads(ask("/api/seq/radial.seq")[2])["text"].startswith("# Pulseq sequence file")


@pytest.mark.parametrize("path", ["/static/../server.py", "/static/%2e%2e/server.py", "/files/results/../README.md",
                                  "/api/seq/..%2f..%2fspiral.seq", "/nothing"])
def test_other_files_are_not_served(ask, path):
    assert ask(path)[0] == 404


def test_requests_from_other_sites_are_refused(ask):
    assert ask("/api/status", Host="example.com")[0] == 400
    assert ask("/api/job/stop", {}, **{"Content-Type": "text/plain"})[0] == 400


def test_wrong_settings_are_explained(ask):
    status, _, body = ask("/api/scan", {"design": "zigzag"})
    assert status == 400
    assert json.loads(body)["error"] == "design must be one of: cartesian, radial, spiral"
