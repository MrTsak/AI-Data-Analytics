#!/usr/bin/env python3
"""Offline launcher for the Diabetes Data Analysis application.

Run ``python desktop.py``. The launcher serves the published web application (the ``web/`` directory
next to this file) from a local server on 127.0.0.1 and opens it in the default browser. Everything the
application needs is in ``web/``: the frozen model files, the evaluation data and the JavaScript that
computes every estimate. Nothing is downloaded, no model is trained and the dataset is not needed, so
the estimates are the same as on the website. The launcher uses the Python standard library only.

Security
--------
* The server listens on the IPv4 loopback address only, on a port the operating system allocates.
* Only regular files inside ``web/`` with an expected file type are served, from a list made at start-up.
  Symbolic links, hidden files and anything outside ``web/`` (the repository, the dataset, Git metadata,
  Python sources, environment files) are never served; each file is checked again when it is requested.
* Directory listings are disabled, and requests whose Host header is not this server's address are
  refused (this blocks DNS-rebinding attacks from other websites).
* Only GET and HEAD are answered. The pages keep their own Content Security Policy and Trusted Types.
* No request is logged and nothing is stored.

Press Ctrl+C to stop the launcher. Closing the browser tab leaves it running.
"""
from __future__ import annotations

import argparse
import http.server
import os
import signal
import socket
import socketserver
import stat
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"
WEB_DIR = Path(__file__).resolve().parent / "web"

# The file types the application uses. Anything else in web/ is not served.
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}

# Files the application cannot work without (tests/test_launcher.py checks this list against the
# pages, the JavaScript imports and the data files the application loads).
REQUIRED = (
    "index.html",
    "el/index.html",
    "styles.css",
    "favicon.svg",
    "vendor/d3.min.js",
    "vendor/plot.umd.min.js",
    "vendor/fonts/dmsans-latin.woff2",
    "vendor/fonts/manrope-latin.woff2",
    "vendor/fonts/manrope-greek.woff2",
    "js/app.js",
    "js/charts.js",
    "js/checks.js",
    "js/compare-charts.js",
    "js/compare.js",
    "js/content.js",
    "js/coverage.js",
    "js/i18n.js",
    "js/identity.js",
    "js/models.js",
    "js/predictor.js",
    "js/sensitivity-data.js",
    "js/sensitivity.js",
    "data/summary.json",
    "data/explore.json",
    "data/clusters.json",
    "data/models.json",
    "data/model_lr.json",
    "data/model_rf.json",
    "data/model_gam.json",
    "data/form.json",
    "data/curves.json",
    "data/importance.json",
    "data/coverage.json",
)

# Sent with every response. The pages' own Content Security Policy (in each page) is unchanged; this
# header only adds frame-ancestors, which a policy in a page cannot set.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-cache",
}


class MissingFilesError(Exception):
    """The application files are incomplete."""


def check_files(web_dir: Path) -> None:
    """Raise MissingFilesError naming every required file that is missing (or not a regular file)."""
    missing = [name for name in REQUIRED if not _regular_file(web_dir / name)]
    if missing:
        raise MissingFilesError(missing)


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(root)
        return True
    except (OSError, ValueError):
        return False


def build_routes(web_dir: Path) -> dict[str, Path]:
    """URL path -> file, for every servable file in web_dir. Symbolic links (to files or directories),
    hidden names and unexpected file types are left out, and every file must resolve inside web_dir."""
    root = web_dir.resolve(strict=True)
    routes: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        dirnames[:] = sorted(n for n in dirnames if not n.startswith(".") and not (here / n).is_symlink())
        for name in filenames:
            path = here / name
            if name.startswith(".") or path.suffix.lower() not in CONTENT_TYPES:
                continue
            if _regular_file(path) and _inside(path, root):
                routes["/" + path.relative_to(root).as_posix()] = path
    return routes


class Handler(http.server.BaseHTTPRequestHandler):
    server: "LocalServer"
    server_version = "local"
    sys_version = ""

    def do_GET(self) -> None:  # noqa: N802 (the standard library's method name)
        self._respond(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._respond(send_body=False)

    def _respond(self, send_body: bool) -> None:
        if self.headers.get("Host", "").strip().lower() != self.server.host_header:
            self.send_error(400, "Unexpected Host header")
            return
        target = self._lookup()
        if isinstance(target, str):  # a redirect, e.g. /el -> /el/
            self.send_response(301)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if target is None:
            self.send_error(404)
            return
        try:
            body = target.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPES[target.suffix.lower()])
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def _lookup(self) -> Path | str | None:
        """The file for this request, a redirect location, or None (404)."""
        if not self.path.startswith("/") or self.path.startswith("//"):
            return None
        raw = urllib.parse.urlsplit(self.path).path
        try:
            path = urllib.parse.unquote(raw, errors="strict")
        except UnicodeDecodeError:
            return None
        if "\x00" in path or "\\" in path or any(part in (".", "..") for part in path.split("/")):
            return None
        key = path + "index.html" if path.endswith("/") else path
        routes = self.server.routes
        if key not in routes:
            # A directory without its trailing slash: redirect so that the page's relative links work.
            return raw + "/" if not path.endswith("/") and path + "/index.html" in routes else None
        target = routes[key]
        # Checked again at request time: the file must still be a regular file inside web/.
        if not (_regular_file(target) and _inside(target, self.server.root)):
            return None
        return target

    def end_headers(self) -> None:
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (standard library signature)
        pass  # no request log: nothing about what is viewed is printed or stored


class LocalServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """A threaded HTTP server on 127.0.0.1 that serves the routes of one web directory."""

    daemon_threads = True
    # SO_REUSEADDR lets a restarted server bind a port that is still in TIME_WAIT on Linux and macOS. On
    # Windows it would let another program take over the port, so there the port is made exclusive.
    allow_reuse_address = os.name != "nt"

    def __init__(self, web_dir: Path, port: int = 0):
        self.root = web_dir.resolve(strict=True)
        self.routes = build_routes(self.root)
        super().__init__((HOST, port), Handler)
        self.host_header = f"{HOST}:{self.server_port}"

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)  # skips HTTPServer's slow host-name lookup
        self.server_name, self.server_port = self.server_address[:2]

    @property
    def url(self) -> str:
        return f"http://{self.host_header}/"


def open_browser(url: str) -> bool:
    """Open url in the default browser; on failure, say where to open it."""
    try:
        opened = webbrowser.open(url, new=2)
    except Exception:  # webbrowser.Error, OSError or a failing browser command
        opened = False
    if not opened:
        print(f"Could not open a browser automatically. Open this address in your browser: {url}", flush=True)
    return opened


def _console_safe() -> None:
    # A console that cannot show every character (e.g. a Unicode path in an error message on an older
    # Windows console) gets escapes instead of an error.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None, web_dir: Path = WEB_DIR) -> int:
    parser = argparse.ArgumentParser(description="Open the Diabetes Data Analysis application offline.")
    parser.add_argument("--no-browser", action="store_true", help="start the server without opening a browser")
    args = parser.parse_args(argv)
    _console_safe()

    try:
        check_files(web_dir)
    except MissingFilesError as err:
        print(f"The application files in {web_dir} are incomplete. Missing:", file=sys.stderr)
        for name in err.args[0]:
            print(f"  {name}", file=sys.stderr)
        return 2
    except OSError as err:
        print(f"Could not read the application files in {web_dir}: {err}", file=sys.stderr)
        return 2
    try:
        server = LocalServer(web_dir)
    except OSError as err:
        print(f"Could not start the local server on {HOST}: {err}", file=sys.stderr)
        return 3

    stop = threading.Event()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    thread.start()
    print(f"Diabetes Data Analysis is running at {server.url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    previous = {}
    for name in ("SIGTERM", "SIGBREAK"):  # SIGBREAK: Ctrl+Break on Windows
        if hasattr(signal, name):
            try:
                previous[name] = signal.signal(getattr(signal, name), lambda *_: stop.set())
            except (ValueError, OSError):  # not the main thread, or not supported here
                pass
    try:
        if not args.no_browser:
            open_browser(server.url)
        while not stop.wait(0.5):  # short waits keep Ctrl+C responsive on every platform
            pass
    except KeyboardInterrupt:
        pass
    finally:
        # A second Ctrl+C while stopping must not interrupt the clean-up.
        try:
            previous.setdefault("SIGINT", signal.signal(signal.SIGINT, signal.SIG_IGN))
        except (ValueError, OSError):
            pass
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        for name, handler in previous.items():
            try:
                signal.signal(getattr(signal, name), handler)
            except (ValueError, OSError, TypeError):
                pass
    print("Stopped.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
