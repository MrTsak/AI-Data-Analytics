#!/usr/bin/env python3
"""Offline launcher for the Diabetes Prediction & Data Analytics application.

Run ``python desktop.py``. The launcher serves the published web application (the ``web/`` directory
next to this file) from a local server on 127.0.0.1 and opens it in the default browser. Everything the
application needs is in ``web/``: the frozen model files, the evaluation data and the JavaScript that
computes every estimate. Nothing is downloaded, no model is trained and the dataset is not needed, so
the estimates are the same as on the website. The launcher uses the Python standard library only.

Security
--------
* The server listens on the IPv4 loopback address only, on a port the operating system allocates.
* Only the files listed in REQUIRED are served. They are checked and read into memory once, at
  start-up, and requests are answered from that copy without touching the file system. A listed file
  must be a regular file reached without any symbolic link or Windows junction. Nothing else is ever
  served, whatever its name or type, so other files placed in ``web/`` (or anything outside it: the
  repository, the dataset, Git metadata, Python sources, environment files) cannot be reached.
* There are no directory listings. A request must carry exactly one Host header naming this server's
  address, which blocks DNS-rebinding attacks from other websites.
* Only GET and HEAD are answered. The pages keep their own Content Security Policy and Trusted Types.
* No request is logged and nothing is stored.

Threat model: the launcher protects the files on this computer from websites open in the browser and
from other computers on the network. It does not protect against programs already running on this
computer: any local program can connect to 127.0.0.1, and a program that can write to ``web/`` can
change the application itself.

Press Ctrl+C to stop the launcher. Closing the browser tab leaves it running.
"""
from __future__ import annotations

import argparse
import errno
import http.server
import os
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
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

# The files the application loads, and the only files the launcher serves. tests/test_launcher.py
# checks this list against the pages, the stylesheet, the JavaScript imports and the data files.
REQUIRED = (
    "index.html",
    "el/index.html",
    "styles.css",
    "noscript.css",
    "favicon.svg",
    "vendor/d3.min.js",
    "vendor/plot.umd.min.js",
    "vendor/fonts/dmsans-latin.woff2",
    "vendor/fonts/dmsans-latin-ext.woff2",
    "vendor/fonts/manrope-latin.woff2",
    "vendor/fonts/manrope-latin-ext.woff2",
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
    "js/shell.js",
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
    """Required application files are missing, or are not regular files inside the web directory."""


def _read_regular_file(path: Path) -> bytes | None:
    """The contents of path if it is a regular file, or None if it is missing or is not a regular file
    (a symbolic link, a directory, a device). The file that is opened must be the one that was checked
    (same device and inode), so a file replaced by a link between the check and the opening is refused.
    Other errors, such as a file that cannot be read, raise OSError."""
    try:
        before = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISREG(before.st_mode):
        return None
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as err:
        if err.errno in (errno.ELOOP, getattr(errno, "EMLINK", None)):  # replaced by a link (O_NOFOLLOW)
            return None
        raise
    with os.fdopen(fd, "rb") as handle:
        after = os.fstat(handle.fileno())
        if not stat.S_ISREG(after.st_mode) or (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino):
            return None
        return handle.read()


def load_files(web_dir: Path) -> dict[str, tuple[bytes, str]]:
    """URL path -> (contents, content type) for every file in REQUIRED, read once at start-up.

    Only the files listed in REQUIRED are ever served: any other file in web_dir is ignored, whatever
    its name or type. A listed file must be a regular file whose real path is exactly its place inside
    web_dir, so a symbolic link or Windows junction anywhere in its path (even one pointing inside
    web_dir) makes it unavailable. Raises MissingFilesError naming every file that is unavailable, and
    OSError if a file exists but cannot be read."""
    try:
        root = web_dir.resolve(strict=True)
    except OSError:
        raise MissingFilesError(list(REQUIRED)) from None
    files: dict[str, tuple[bytes, str]] = {}
    missing = []
    for name in REQUIRED:
        path = root.joinpath(*name.split("/"))
        try:
            real = path.resolve(strict=True)
        except OSError:
            real = None
        body = _read_regular_file(path) if real == path else None
        if body is None:
            missing.append(name)
        else:
            files["/" + name] = (body, CONTENT_TYPES[path.suffix.lower()])
    if missing:
        raise MissingFilesError(missing)
    return files


class Handler(http.server.BaseHTTPRequestHandler):
    server: "LocalServer"
    server_version = "local"
    sys_version = ""
    timeout = 30  # seconds; an idle connection is closed instead of holding a thread

    def do_GET(self) -> None:  # noqa: N802 (the standard library's method name)
        self._respond(send_body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        self._respond(send_body=False)

    def _respond(self, send_body: bool) -> None:
        hosts = self.headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0].strip().lower() != self.server.host_header:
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
        body, content_type = target
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def _lookup(self) -> tuple[bytes, str] | str | None:
        """The file for this request, a redirect location, or None (404). Requests are answered from
        the files read at start-up; the file system is never consulted here."""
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
        files = self.server.files
        if key in files:
            return files[key]
        # A directory without its trailing slash: redirect so that the page's relative links work.
        return raw + "/" if not path.endswith("/") and path + "/index.html" in files else None

    def end_headers(self) -> None:
        for name, value in SECURITY_HEADERS.items():
            self.send_header(name, value)
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (standard library signature)
        pass  # no request log: nothing about what is viewed is printed or stored


class LocalServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """A threaded HTTP server on 127.0.0.1 that serves the required files of one web directory."""

    daemon_threads = True
    # SO_REUSEADDR lets a restarted server bind a port that is still in TIME_WAIT on Linux and macOS. On
    # Windows it would let another program take over the port, so there the port is made exclusive.
    allow_reuse_address = os.name != "nt"

    def __init__(self, files: dict[str, tuple[bytes, str]], port: int = 0):
        self.files = files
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
        print(f"Could not open your browser automatically. Open this address manually: {url}", flush=True)
    return opened


def _console_safe() -> None:
    # A console that cannot show every character (e.g. a Unicode path in an error message on an older
    # Windows console) gets escapes instead of an error.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


# Shutdown requests: Ctrl+C (SIGINT), SIGTERM, and Ctrl+Break on Windows (SIGBREAK).
STOP_SIGNALS = ("SIGINT", "SIGTERM", "SIGBREAK")


def _handle_stop_requests() -> tuple[list[bool], dict]:
    """Make every shutdown request only record that it happened; return that record and the previous handlers.

    Nothing is raised asynchronously, so a request can neither interrupt the announcement or the clean-up
    nor be lost in between, and repeated requests change nothing. The handler only sets a list item: it
    must not take a lock (as threading.Event.set does), because it runs in the main thread between any two
    instructions, possibly while that thread already holds the lock.
    """
    requested = [False]

    def request_stop(signum, frame):
        requested[0] = True

    previous = {}
    for name in STOP_SIGNALS:
        if hasattr(signal, name):
            try:
                previous[name] = signal.signal(getattr(signal, name), request_stop)
            except (ValueError, OSError):  # not the main thread, or not supported here
                pass
    return requested, previous


def _restore_handlers(previous: dict) -> None:
    for name, handler in previous.items():
        try:
            signal.signal(getattr(signal, name), handler)
        except (ValueError, OSError, TypeError):  # TypeError: a handler installed outside Python
            pass


def main(argv: list[str] | None = None, web_dir: Path = WEB_DIR, *, restore_signals: bool = True) -> int:
    parser = argparse.ArgumentParser(
        description="Launch Diabetes Prediction & Data Analytics locally, without an internet connection or the original dataset.",
        epilog="Press Ctrl+C to stop the local server.",
    )
    parser.add_argument("--no-browser", action="store_true", help="Start the local server without opening a browser automatically.")
    args = parser.parse_args(argv)
    _console_safe()

    # Installed before anything starts, so a request at any later moment is honoured. When run as a
    # script, the handlers stay until the process ends: restoring the default Ctrl+C handler would reopen a
    # window in which a late Ctrl+C ends the process with a traceback.
    requested, previous = _handle_stop_requests()
    try:
        return _run(args, web_dir, requested)
    finally:
        if restore_signals:
            _restore_handlers(previous)


def _run(args: argparse.Namespace, web_dir: Path, requested: list[bool]) -> int:
    try:
        files = load_files(web_dir)
    except MissingFilesError as err:
        print(f"Required application files are missing from {web_dir}:", file=sys.stderr)
        for name in err.args[0]:
            print(f"  {name}", file=sys.stderr)
        return 2
    except OSError as err:
        print(f"Could not read the application files in {web_dir}: {err}", file=sys.stderr)
        return 2
    try:
        server = LocalServer(files)
    except OSError as err:
        print(f"Could not start the local server on {HOST}: {err}", file=sys.stderr)
        return 3

    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    thread.start()
    try:
        print(f"Diabetes Prediction & Data Analytics is running locally at {server.url}", flush=True)
        print("Press Ctrl+C to stop the local server.", flush=True)
        if not args.no_browser:
            open_browser(server.url)
        while not requested[0]:
            time.sleep(0.2)  # a request is noticed within 0.2 s
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    print("Local server stopped.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(restore_signals=False))
