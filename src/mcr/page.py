"""The search page (PLAN-7.md, step 5). Only this computer can open it."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

PAGE = Path(__file__).with_name("page.html")
RULES = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'"


def make_server(library, port, show=20, show_deep=100):
    """A server for this computer alone. One search runs at a time, because there is one graphics card.

    A deep search shows more results: in the test of PLAN-8.md it found more in the first 100, not in
    the first 20.
    """
    one_at_a_time = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            address = urlsplit(self.path)
            # Another website could point its own name at this computer; its pages must not read results.
            if self.headers.get("Host", "").rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
                self._answer(403, "text/plain", "only for this computer")
            elif address.path == "/":
                self._answer(200, "text/html", PAGE.read_text())
            elif address.path == "/collections":
                found = [{"name": name, "size": library.size(name)} for name in library.names()]
                self._answer(200, "application/json", json.dumps(found))
            elif address.path == "/search":
                asked = parse_qs(address.query)
                self._search(asked.get("q", [""])[0], asked.get("in", [""])[0], "deep" in asked)
            else:
                self._answer(404, "text/plain", "there is no such page")

        def _search(self, words, name, deep):
            """Send each list as one line of JSON, as soon as it is there."""
            if not words.strip():
                self._answer(400, "text/plain", "the search is empty")
            elif name not in library.names():
                self._answer(404, "text/plain", f'there is no collection "{name}"')
            else:
                self._start(200, "application/x-ndjson")
                try:
                    with one_at_a_time:
                        for step in library.search(name, words, show_deep if deep else show, deep):
                            self._line(step)
                except ConnectionError:
                    pass  # the page was closed, or asked for something else
                except ValueError as problem:  # a search that can't be done
                    self._line({"problem": str(problem)})
                except Exception as problem:
                    self._line({"problem": str(problem)})
                    raise

        def _line(self, content):
            self.wfile.write(json.dumps(content).encode() + b"\n")
            self.wfile.flush()

        def _answer(self, status, kind, content):
            self._start(status, kind)
            self.wfile.write(content.encode())

        def _start(self, status, kind):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Security-Policy", RULES)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def log_message(self, *args):
            pass  # searches are private, so they are not written down

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
