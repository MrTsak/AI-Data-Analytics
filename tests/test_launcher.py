"""Tests for the offline launcher (desktop.py).

Standard library and pytest only, and no fixture from tests/conftest.py, so the file also runs with
``pytest --noconftest tests/test_launcher.py`` on machines without the analysis dependencies (the
Windows and macOS CI jobs). Most tests start the real launcher as a separate process from a copy of
the application in a directory whose path contains spaces and non-ASCII characters, with a different
working directory, without site-packages (so no numpy, pandas or scikit-learn) and without the dataset.
"""
from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import locale
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
WINDOWS = os.name == "nt"

spec = importlib.util.spec_from_file_location("desktop", ROOT / "desktop.py")
desktop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(desktop)

URL_LINE = re.compile(r"running locally at (http://127\.0\.0\.1:(\d+)/)")

# The approved console wording (Phase E2).
STARTED = "Diabetes Prediction & Data Analytics is running locally at {url}"
HOW_TO_STOP = "Press Ctrl+C to stop the local server."
STOPPED = "Local server stopped."
NO_BROWSER = "Could not open your browser automatically. Open this address manually: {url}"
MISSING = "Required application files are missing from {dir}:"
UNREADABLE = "Could not read the application files in {dir}: {error}"
NO_SERVER = "Could not start the local server on 127.0.0.1: {error}"
HELP_DESCRIPTION = "Launch Diabetes Prediction & Data Analytics locally, without an internet connection or the original dataset."
HELP_NO_BROWSER = "Start the local server without opening a browser automatically."
HELP_EPILOG = "Press Ctrl+C to stop the local server."


# ---------- helpers ----------

@pytest.fixture(scope="module")
def app_copy(tmp_path_factory):
    """desktop.py and web/ copied to a path with spaces and non-ASCII characters, with no data/ folder
    (so no dataset) and no analysis package next to it."""
    base = tmp_path_factory.mktemp("launcher") / "Offline app – δοκιμή ü"
    base.mkdir()
    shutil.copy2(ROOT / "desktop.py", base / "desktop.py")
    shutil.copytree(WEB, base / "web", symlinks=True)
    return base


def fresh_copy(tmp_path: Path) -> Path:
    base = tmp_path / "Copy with spaces – ελληνικά"
    base.mkdir()
    shutil.copy2(ROOT / "desktop.py", base / "desktop.py")
    shutil.copytree(WEB, base / "web", symlinks=True)
    return base


class Launcher:
    """desktop.py running in its own process, started from `cwd` (not the launcher's folder)."""

    def __init__(self, launcher: Path, cwd: Path, env: dict | None = None, args=("--no-browser",)):
        # -I: isolated (no user site, no PYTHON* variables); -S: no site-packages at all, so the launcher
        # must work with the standard library alone.
        cmd = [sys.executable, "-I", "-S", str(launcher), *args]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace", creationflags=flags)
        self.lines: queue.Queue[str] = queue.Queue()
        self.out: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        self.url, self.port = self._wait_for_url()

    def _read(self):
        for line in self.proc.stdout:
            self.out.append(line)
            self.lines.put(line)

    def _wait_for_url(self, timeout=30):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                line = self.lines.get(timeout=0.2)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise AssertionError(f"launcher exited early: {self.proc.returncode}\n{self.proc.stderr.read()}")
                continue
            m = URL_LINE.search(line)
            if m:
                return m.group(1), int(m.group(2))
        raise AssertionError("launcher did not print its address")

    def interrupt(self):
        """What the user's Ctrl+C sends (Ctrl+Break on Windows, where Ctrl+C cannot target one process)."""
        self.proc.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGINT)

    def stop(self, timeout=15):
        if self.proc.poll() is None:
            self.interrupt()
        try:
            self.proc.wait(timeout=timeout)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
        return self.proc.returncode, "".join(self.out), self.proc.stderr.read()


@pytest.fixture(scope="module")
def running(app_copy, tmp_path_factory):
    elsewhere = tmp_path_factory.mktemp("another working directory")
    launcher = Launcher(app_copy / "desktop.py", cwd=elsewhere)
    yield launcher
    launcher.stop()


def request(port, path, method="GET", host="default", headers=None):
    conn = http.client.HTTPConnection(desktop.HOST, port, timeout=10)
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    if host is not None:
        conn.putheader("Host", f"{desktop.HOST}:{port}" if host == "default" else host)
    for k, v in (headers or {}).items():
        conn.putheader(k, v)
    conn.endheaders()
    res = conn.getresponse()
    body = res.read()
    conn.close()
    return res.status, dict(res.getheaders()), body


def raw_request(port, data: bytes) -> bytes:
    with socket.create_connection((desktop.HOST, port), timeout=10) as s:
        s.sendall(data)
        chunks = []
        while chunk := s.recv(65536):
            chunks.append(chunk)
    return b"".join(chunks)


def can_symlink(tmp_path: Path) -> bool:
    try:
        (tmp_path / "probe-link").symlink_to(tmp_path)
        return True
    except (OSError, NotImplementedError):
        return False


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------- start-up ----------

def test_starts_from_another_directory_without_dependencies_or_dataset(running, app_copy):
    assert not (app_copy / "data").exists() and not (app_copy / "analysis").exists()
    # The interpreter the launcher runs under cannot import the analysis dependencies.
    probe = subprocess.run([sys.executable, "-I", "-S", "-c",
                            "import importlib.util as u; print([m for m in ('numpy','pandas','sklearn') if u.find_spec(m)])"],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == "[]"
    assert running.proc.poll() is None
    assert 1024 <= running.port <= 65535
    assert running.url == f"http://127.0.0.1:{running.port}/"


def test_serves_the_english_and_greek_pages(running):
    for path, lang in (("/", 'lang="en"'), ("/el/", 'lang="el"')):
        status, headers, body = request(running.port, path)
        assert status == 200
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        text = body.decode("utf-8")
        assert lang in text and 'http-equiv="Content-Security-Policy"' in text
        assert body == (WEB / ("index.html" if path == "/" else "el/index.html")).read_bytes()
    status, headers, _ = request(running.port, "/el")
    assert status == 301 and headers["Location"] == "/el/"


def test_serves_every_required_file_unchanged(running):
    for name in desktop.REQUIRED:
        status, headers, body = request(running.port, "/" + name)
        assert status == 200, name
        assert sha(body) == sha((WEB / name).read_bytes()), name
        assert headers["Content-Type"] == desktop.CONTENT_TYPES[Path(name).suffix], name


def test_serves_every_model_and_evaluation_file(running):
    files = sorted(p.name for p in (WEB / "data").glob("*.json"))
    assert {"model_lr.json", "model_rf.json", "model_gam.json", "models.json", "curves.json",
            "importance.json", "coverage.json"} <= set(files)
    # parity.json holds the published test cases; the application does not load it, so it is not served.
    assert set(files) - {n.split("/")[1] for n in desktop.REQUIRED if n.startswith("data/")} == {"parity.json"}
    files.remove("parity.json")
    for name in files:
        status, _, body = request(running.port, f"/data/{name}")
        assert status == 200 and body == (WEB / "data" / name).read_bytes(), name
        json.loads(body)


def test_security_headers_and_methods(running):
    status, headers, body = request(running.port, "/", method="HEAD")
    assert status == 200 and body == b"" and int(headers["Content-Length"]) > 0
    for name, value in desktop.SECURITY_HEADERS.items():
        assert headers[name] == value
    assert "Python" not in headers.get("Server", "")
    for method in ("POST", "PUT", "DELETE", "OPTIONS", "PATCH"):
        assert request(running.port, "/", method=method)[0] == 501, method


# ---------- network exposure ----------

def test_listens_on_ipv4_loopback_only(running):
    server = desktop.LocalServer(desktop.load_files(WEB))
    try:
        assert server.socket.family == socket.AF_INET
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.server_close()
    # Not reachable on IPv6 loopback or on this machine's network address.
    try:
        ipv6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    except OSError:  # no IPv6 on this machine
        ipv6 = None
    if ipv6 is not None:
        with ipv6 as s:
            s.settimeout(2)
            assert s.connect_ex(("::1", running.port)) != 0
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # no packet is sent; this only picks the outgoing interface
            lan = s.getsockname()[0]
    except OSError:
        lan = None
    if lan and not lan.startswith("127."):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(2)
            assert s.connect_ex((lan, running.port)) != 0


def test_ports_are_allocated_automatically():
    files = desktop.load_files(WEB)
    a, b = desktop.LocalServer(files), desktop.LocalServer(files)
    try:
        assert a.server_port != b.server_port and 0 not in (a.server_port, b.server_port)
    finally:
        a.server_close()
        b.server_close()


@pytest.mark.parametrize("host", [None, "localhost:{port}", "127.0.0.1", "evil.example", "evil.example:{port}",
                                  "127.0.0.1:{port}.evil.example", "0.0.0.0:{port}", "[::1]:{port}"])
def test_rejects_unexpected_host_headers(running, host):
    if host is None:  # no Host header at all
        reply = raw_request(running.port, b"GET / HTTP/1.0\r\n\r\n")
        assert reply.startswith(b"HTTP/1.0 400")
        return
    assert request(running.port, "/", host=host.format(port=running.port))[0] == 400


@pytest.mark.parametrize("headers", [
    b"Host: 127.0.0.1:{port}\r\nHost: 127.0.0.1:{port}\r\n",  # duplicate, even when both are right
    b"Host: 127.0.0.1:{port}\r\nHost: evil.example\r\n",
    b"Host: evil.example\r\nHost: 127.0.0.1:{port}\r\n",
    b"Host:\r\n",
    b"Host: 127.0.0.1:{port}:80\r\n",
    b"Host: 127.0.0.1:{port}/x\r\n",
    b"Host: 127.0.0.1:0{port}\r\n",
    b"Host: 127.0.0.1.:{port}\r\n",
    b"Host: user@127.0.0.1:{port}\r\n",
    b"Host: 2130706433:{port}\r\n",  # 127.0.0.1 written as a number
])
def test_rejects_duplicate_and_malformed_host_headers(running, headers):
    head = headers.replace(b"{port}", str(running.port).encode())
    reply = raw_request(running.port, b"GET / HTTP/1.1\r\n" + head + b"Connection: close\r\n\r\n")
    assert reply.split(b"\r\n", 1)[0].split()[1] == b"400", reply[:80]


def test_the_expected_host_header_is_accepted_in_any_case(running):
    reply = raw_request(running.port, f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{running.port}\r\nConnection: close\r\n\r\n".encode())
    assert reply.split(b"\r\n", 1)[0].split()[1] == b"200"


def test_idle_connections_are_closed(monkeypatch):
    assert isinstance(desktop.Handler.timeout, (int, float)) and 0 < desktop.Handler.timeout <= 60
    monkeypatch.setattr(desktop.Handler, "timeout", 1)
    server = desktop.LocalServer(desktop.load_files(WEB))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection((desktop.HOST, server.server_port), timeout=10) as s:
            started = time.monotonic()
            assert s.recv(1) == b""  # closed by the server, without a request
            assert time.monotonic() - started < 5
    finally:
        server.shutdown()
        server.server_close()


# ---------- what is never served ----------

@pytest.mark.parametrize("path", ["/data/", "/js/", "/vendor/", "/vendor/fonts/", "/el/../data/"])
def test_no_directory_listings(running, path):
    assert request(running.port, path)[0] == 404


@pytest.mark.parametrize("path", [
    "/../desktop.py", "/%2e%2e/desktop.py", "/%2E%2E%2Fdesktop.py", "/js/../../desktop.py", "/..%2fdesktop.py",
    "/data/%2e%2e%2f%2e%2e%2fdesktop.py", "/data/..%5c..%5cdesktop.py", "/data%5cform.json", "//desktop.py",
    "/./index.html", "/%00", "/index.html%00.json", "/%ff", "/web/index.html", "/desktop.py",
    "/data/sample.csv", "/../data/sample.csv", "/.git/config", "/../.git/config", "/.env", "/../.env",
    "/../analysis/models.py", "/vendor/d3-LICENSE", "/js/app.js.map", "http://127.0.0.1/../desktop.py",
])
def test_rejects_traversal_and_unlisted_files(running, path):
    assert request(running.port, path)[0] == 404


def test_only_the_listed_files_are_ever_served(tmp_path):
    """Files placed in web/ are not served merely because their type is allowed: only REQUIRED is."""
    base = fresh_copy(tmp_path)
    web = base / "web"
    planted = {"secrets.json": '{"token": "x"}', "data/sample.json": "[]", "data/parity.json.bak.json": "{}",
               "js/config.js": "export const key = 1;", "notes.txt": "private", "el/private.html": "<p>x</p>",
               "styles.min.css": "", ".env": "SECRET=1", ".hidden.json": "{}", "data/dump.csv": "a,b",
               "desktop.py": "x = 1", ".git/config": "[core]"}
    for name, text in planted.items():
        (web / name).parent.mkdir(parents=True, exist_ok=True)
        (web / name).write_text(text, encoding="utf-8")
    assert sorted(desktop.load_files(web)) == sorted("/" + n for n in desktop.REQUIRED)
    launcher = Launcher(base / "desktop.py", cwd=tmp_path)
    try:
        for name in planted:
            assert request(launcher.port, "/" + name)[0] == 404, name
        # Files of the published site that the application does not load are not served either.
        for name in ("og-image.png", "og-image-el.png", "data/parity.json", "vendor/d3-LICENSE", "vendor/fonts/Manrope-OFL.txt"):
            assert (WEB / name).exists(), name
            assert request(launcher.port, "/" + name)[0] == 404, name
    finally:
        launcher.stop()


def run_to_exit(base: Path, cwd: Path):
    return subprocess.run([sys.executable, "-I", "-S", str(base / "desktop.py"), "--no-browser"], cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)


def test_required_files_reached_through_symbolic_links_are_refused(tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("this system does not allow creating symbolic links")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"secret": true}')
    # A file link out of web/, a file link inside web/, and a directory link (to a full copy of data/).
    base = fresh_copy(tmp_path)
    web = base / "web"
    (web / "data" / "form.json").unlink()
    (web / "data" / "form.json").symlink_to(outside / "secret.json")
    (web / "data" / "summary.json").rename(web / "summary-real.json")
    (web / "data" / "summary.json").symlink_to(web / "summary-real.json")
    shutil.copytree(web / "vendor", outside / "vendor")
    shutil.rmtree(web / "vendor")
    (web / "vendor").symlink_to(outside / "vendor", target_is_directory=True)
    proc = run_to_exit(base, tmp_path)
    assert proc.returncode == 2 and proc.stdout == ""
    listed = {line.strip() for line in proc.stderr.splitlines()[1:]}
    assert listed == {"data/form.json", "data/summary.json"} | {n for n in desktop.REQUIRED if n.startswith("vendor/")}


def test_links_outside_the_list_are_never_followed(tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("this system does not allow creating symbolic links")
    base = fresh_copy(tmp_path)
    web = base / "web"
    (web / "repo").symlink_to(ROOT, target_is_directory=True)
    (web / "leak.json").symlink_to(ROOT / "desktop.py")
    launcher = Launcher(base / "desktop.py", cwd=tmp_path)
    try:
        for path in ("/repo/desktop.py", "/repo/web/index.html", "/repo/", "/leak.json", "/repo/.git/config"):
            assert request(launcher.port, path)[0] == 404, path
    finally:
        launcher.stop()


# Directory junctions exist on Windows only. The test is defined there only (rather than skipped
# elsewhere) so that REQUIRE_SYNTHETIC=1 runs, which allow no skips, still pass on Linux.
if WINDOWS:
    def test_required_files_reached_through_a_junction_are_refused(tmp_path):
        import _winapi
        outside = tmp_path / "outside"
        base = fresh_copy(tmp_path)
        web = base / "web"
        shutil.copytree(web / "data", outside / "data")
        shutil.rmtree(web / "data")
        _winapi.CreateJunction(str(outside / "data"), str(web / "data"))
        assert (web / "data" / "form.json").exists()  # the junction works
        proc = run_to_exit(base, tmp_path)
        assert proc.returncode == 2
        assert {line.strip() for line in proc.stderr.splitlines()[1:]} == {n for n in desktop.REQUIRED if n.startswith("data/")}


def test_an_application_folder_reached_through_a_link_works(tmp_path):
    """Links above web/ (for example a linked home or temporary folder) are the user's choice."""
    if not can_symlink(tmp_path):
        pytest.skip("this system does not allow creating symbolic links")
    real = tmp_path / "real"
    real.mkdir()
    base = fresh_copy(real)
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)
    launcher = Launcher(tmp_path / "linked" / base.name / "desktop.py", cwd=tmp_path)
    try:
        assert request(launcher.port, "/")[0] == 200
    finally:
        launcher.stop()


def test_files_are_served_from_the_copy_read_at_start_up(tmp_path):
    """Changing, replacing or linking a file after start-up changes nothing that is served: requests
    never open files, so there is no check-then-open race."""
    base = fresh_copy(tmp_path)
    web = base / "web"
    original = (web / "data" / "summary.json").read_bytes()
    launcher = Launcher(base / "desktop.py", cwd=tmp_path)
    try:
        (web / "data" / "summary.json").write_text('{"changed": true}')
        (web / "data" / "form.json").unlink()
        if can_symlink(tmp_path):
            (web / "data" / "form.json").symlink_to(ROOT / "desktop.py")
        (web / "late.json").write_text("{}")
        assert request(launcher.port, "/data/summary.json")[2] == original
        assert request(launcher.port, "/data/form.json")[2] == (WEB / "data" / "form.json").read_bytes()
        assert request(launcher.port, "/late.json")[0] == 404
    finally:
        launcher.stop()


def test_a_file_swapped_between_check_and_open_is_refused(tmp_path, monkeypatch):
    """At start-up the file opened must be the file checked: a swap in between is detected."""
    target = tmp_path / "web.json"
    target.write_text("{}")
    other = tmp_path / "other.json"
    other.write_text('{"other": true}')
    real_open = os.open

    def swap_then_open(path, flags, *args):
        os.replace(other, target)  # a different file now has the checked name
        return real_open(path, flags, *args)

    monkeypatch.setattr(desktop.os, "open", swap_then_open)
    assert desktop._read_regular_file(target) is None
    monkeypatch.undo()
    if can_symlink(tmp_path):
        (tmp_path / "secret.json").write_text('{"secret": true}')
        link_target = tmp_path / "linked.json"
        link_target.write_text("{}")

        def link_then_open(path, flags, *args):
            os.remove(link_target)
            os.symlink(tmp_path / "secret.json", link_target)
            return real_open(path, flags, *args)

        monkeypatch.setattr(desktop.os, "open", link_then_open)
        assert desktop._read_regular_file(link_target) is None


def test_unreadable_application_files(tmp_path, monkeypatch, capsys):
    base = fresh_copy(tmp_path)

    def denied(path, flags, *args):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(desktop.os, "open", denied)
    assert desktop.main(["--no-browser"], web_dir=base / "web") == 2
    err = capsys.readouterr().err
    assert err.startswith(UNREADABLE.format(dir=base / "web", error="")) and "Permission denied" in err


# ---------- the required-file list matches the application ----------

def test_required_files_match_what_the_application_loads():
    needed = set()
    for page, prefix in ((WEB / "index.html", ""), (WEB / "el" / "index.html", "el/")):
        needed.add(prefix + "index.html")
        for ref in re.findall(r'(?:src|href)="([^"#:]+)"', page.read_text(encoding="utf-8")):
            if ref.endswith("/"):
                continue
            needed.add(os.path.normpath(prefix + ref).replace(os.sep, "/"))
    # JavaScript modules reachable from app.js through static imports.
    todo, seen = ["js/app.js"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for ref in re.findall(r"""^\s*import\b[^'"]*['"](\.[^'"]+)['"]""", (WEB / name).read_text(encoding="utf-8"), re.M):
            todo.append(os.path.normpath(os.path.join(os.path.dirname(name), ref)).replace(os.sep, "/"))
    needed |= seen
    # Fonts and images the stylesheet loads (each font only when its characters are on the page).
    for ref in re.findall(r'url\("?([^")]+)"?\)', (WEB / "styles.css").read_text(encoding="utf-8")):
        needed.add(os.path.normpath(ref).replace(os.sep, "/"))
    app = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    files = re.search(r"const FILES = \[([^\]]+)\]", app).group(1)
    needed |= {f"data/{n}.json" for n in re.findall(r"'([^']+)'", files)} | {"data/coverage.json"}
    assert needed == set(desktop.REQUIRED)


# ---------- failures and shutdown ----------

def test_missing_application_files(tmp_path, capsys):
    base = fresh_copy(tmp_path)
    (base / "web" / "data" / "model_gam.json").unlink()
    (base / "web" / "js" / "sensitivity.js").unlink()
    proc = subprocess.run([sys.executable, "-I", "-S", str(base / "desktop.py"), "--no-browser"], cwd=tmp_path,
                          capture_output=True, timeout=30)
    assert proc.returncode == 2
    # The launcher writes in the console's encoding, with escapes for characters it cannot show (for
    # example Greek letters in a path on a Windows console using code page 1252).
    enc = locale.getpreferredencoding(False)
    shown = MISSING.format(dir=base / "web").encode(enc, "backslashreplace").decode(enc)
    assert proc.stderr.decode(enc).splitlines() == [shown, "  js/sensitivity.js", "  data/model_gam.json"]
    assert proc.stdout == b""
    # The whole web directory missing.
    assert desktop.main(["--no-browser"], web_dir=tmp_path / "nowhere") == 2
    err = capsys.readouterr().err.splitlines()
    assert err[0] == MISSING.format(dir=tmp_path / "nowhere") and len(err) == 1 + len(desktop.REQUIRED)


def test_server_start_failure(monkeypatch, capsys):
    def fail(*a, **k):
        raise OSError("address unavailable")
    monkeypatch.setattr(desktop, "LocalServer", fail)
    assert desktop.main(["--no-browser"]) == 3
    assert capsys.readouterr().err == NO_SERVER.format(error="address unavailable") + "\n"


@pytest.mark.parametrize("behaviour", ["raises", "returns false"])
def test_browser_failure_prints_the_address(monkeypatch, capsys, behaviour):
    def fake_open(url, new=0):
        if behaviour == "raises":
            raise desktop.webbrowser.Error("no runnable browser")
        return False
    monkeypatch.setattr(desktop.webbrowser, "open", fake_open)
    assert desktop.open_browser("http://127.0.0.1:1234/") is False
    assert capsys.readouterr().out == NO_BROWSER.format(url="http://127.0.0.1:1234/") + "\n"


# Linux only: there the BROWSER command is the only browser webbrowser tries. On macOS it falls back to the
# system's `open` command, and on Windows to the registered default browser. The failure path itself is
# tested on every system by test_browser_failure_prints_the_address.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="webbrowser falls back to the system browser here")
def test_browser_command_failure_keeps_the_server_running(tmp_path, app_copy):
    env = {"BROWSER": "false", "PATH": os.environ.get("PATH", "")}
    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path, env=env, args=())
    try:
        end = time.monotonic() + 15
        while time.monotonic() < end and not any("Open this address manually" in line for line in launcher.out):
            time.sleep(0.1)
        assert NO_BROWSER.format(url=launcher.url) + "\n" in launcher.out
        assert request(launcher.port, "/")[0] == 200
    finally:
        code, _, err = launcher.stop()
    assert code == 0 and "Traceback" not in err


def _port_released(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(2)
        assert s.connect_ex((desktop.HOST, port)) != 0, "still accepting connections"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if not WINDOWS:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((desktop.HOST, port))  # the port is free again


def test_ctrl_c_stops_cleanly_and_releases_the_port(app_copy, tmp_path):
    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path)
    assert request(launcher.port, "/")[0] == 200
    code, out, err = launcher.stop()
    assert code == 0, err
    assert out.splitlines() == [STARTED.format(url=launcher.url), HOW_TO_STOP, STOPPED]
    assert err == ""
    _port_released(launcher.port)


@pytest.mark.skipif(WINDOWS, reason="POSIX signals")
def test_repeated_ctrl_c_and_sigterm(app_copy, tmp_path):
    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path)
    launcher.interrupt()
    launcher.interrupt()  # a second Ctrl+C while stopping
    code, out, err = launcher.stop()
    assert code == 0 and err == "" and out.splitlines()[-1] == STOPPED
    _port_released(launcher.port)

    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path)
    launcher.proc.send_signal(signal.SIGTERM)
    code, out, err = launcher.stop()
    assert code == 0 and err == "" and out.splitlines()[-1] == STOPPED
    _port_released(launcher.port)



# Runs desktop.py as `python desktop.py` would, but pauses at one point of its lifecycle until the test has
# sent its signals, so the timing does not depend on chance:
#   "ready":   just after the first line announcing the address has been printed;
#   "cleanup": at the start of the clean-up, i.e. the first signal-handler change after the announcement
#              or the server shutdown, whichever comes first.
# The pause writes `paused` in LAUNCHER_SYNC_DIR and waits for the test to create `resume`.
PAUSE_HOOK = r"""
import builtins, os, runpy, signal, socketserver, sys, time
from pathlib import Path

sync, where = Path(os.environ["LAUNCHER_SYNC_DIR"]), os.environ["LAUNCHER_PAUSE_AT"]
state = {"announced": False, "paused": False}

def pause():
    if state["paused"]:
        return
    state["paused"] = True
    (sync / "paused").write_text(where)
    while not (sync / "resume").exists():
        time.sleep(0.01)

real_print, real_shutdown, real_signal = builtins.print, socketserver.BaseServer.shutdown, signal.signal

def hooked_print(*args, **kwargs):
    real_print(*args, **kwargs)
    if args and str(args[0]).startswith("Diabetes Prediction & Data Analytics is running locally at"):
        state["announced"] = True
        if where == "ready":
            pause()

def hooked_shutdown(self):
    if where == "cleanup":
        pause()
    real_shutdown(self)

def hooked_signal(signum, handler):
    if where == "cleanup" and state["announced"]:
        pause()
    return real_signal(signum, handler)

builtins.print, socketserver.BaseServer.shutdown, signal.signal = hooked_print, hooked_shutdown, hooked_signal
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _paused_launcher(app_copy, tmp_path, where):
    hook, sync = tmp_path / "pause_hook.py", tmp_path / "sync"
    hook.write_text(PAUSE_HOOK, encoding="utf-8")
    sync.mkdir()
    env = {**os.environ, "LAUNCHER_SYNC_DIR": str(sync), "LAUNCHER_PAUSE_AT": where}
    launcher = Launcher(hook, cwd=tmp_path, env=env, args=(str(app_copy / "desktop.py"), "--no-browser"))
    return launcher, sync


def _wait_until_paused(launcher, sync, timeout=15):
    end = time.monotonic() + timeout
    while not (sync / "paused").exists():
        assert launcher.proc.poll() is None, f"launcher exited early: {launcher.proc.returncode}"
        assert time.monotonic() < end, "the launcher never reached the pause point"
        time.sleep(0.01)


def _finish(launcher, sync, timeout=15):
    (sync / "resume").write_text("")
    try:
        launcher.proc.wait(timeout=timeout)
    finally:
        if launcher.proc.poll() is None:
            launcher.proc.kill()
    return launcher.proc.returncode, "".join(launcher.out), launcher.proc.stderr.read()


@pytest.mark.skipif(WINDOWS, reason="POSIX signals")
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["ctrl-c", "sigterm"])
def test_stop_request_right_after_the_address_is_announced(app_copy, tmp_path, signum):
    # The request arrives after the first line and before the second: it must stop the server cleanly,
    # not end the process with a traceback or be lost.
    launcher, sync = _paused_launcher(app_copy, tmp_path, "ready")
    _wait_until_paused(launcher, sync)
    launcher.proc.send_signal(signum)
    time.sleep(0.2)  # let the signal be handled while the launcher is still paused
    code, out, err = _finish(launcher, sync)
    assert code == 0, err
    assert err == ""
    assert out.splitlines() == [STARTED.format(url=launcher.url), HOW_TO_STOP, STOPPED]
    _port_released(launcher.port)


@pytest.mark.skipif(WINDOWS, reason="POSIX signals")
def test_repeated_stop_requests_during_cleanup(app_copy, tmp_path):
    # The first Ctrl+C starts the clean-up; further Ctrl+C and SIGTERM arriving during it are ignored
    # and the clean-up still completes.
    launcher, sync = _paused_launcher(app_copy, tmp_path, "cleanup")
    assert request(launcher.port, "/")[0] == 200
    launcher.proc.send_signal(signal.SIGINT)
    _wait_until_paused(launcher, sync)
    for signum in (signal.SIGINT, signal.SIGINT, signal.SIGTERM, signal.SIGINT):
        launcher.proc.send_signal(signum)
        time.sleep(0.05)
    code, out, err = _finish(launcher, sync)
    assert code == 0, err
    assert err == ""
    assert out.splitlines() == [STARTED.format(url=launcher.url), HOW_TO_STOP, STOPPED]
    _port_released(launcher.port)


def test_signal_handlers_are_restored_when_start_up_fails(tmp_path):
    # Called as a function (not as a script), main() gives back the caller's handlers on every exit path,
    # including the early ones; here the application files are missing.
    names = [n for n in desktop.STOP_SIGNALS if hasattr(signal, n)]
    before = {n: signal.getsignal(getattr(signal, n)) for n in names}
    assert desktop.main(["--no-browser"], web_dir=tmp_path / "nowhere") == 2
    assert {n: signal.getsignal(getattr(signal, n)) for n in names} == before

def test_help_uses_the_approved_wording(tmp_path):
    proc = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "desktop.py"), "--help"], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=30,
                          env={**os.environ, "COLUMNS": "200"})
    assert proc.returncode == 0
    out = proc.stdout
    assert out.startswith("usage: desktop.py [-h] [--no-browser]\n")
    assert f"\n{HELP_DESCRIPTION}\n" in out
    assert re.search(r"\n  -h, --help +show this help message and exit\n", out)
    assert re.search(rf"\n  --no-browser +{re.escape(HELP_NO_BROWSER)}\n", out)
    assert out.endswith(f"\n{HELP_EPILOG}\n")


def test_launcher_imports_only_the_standard_library():
    import ast
    tree = ast.parse((ROOT / "desktop.py").read_text(encoding="utf-8"))
    top = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            top |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports"
            top.add(node.module.split(".")[0])
    assert {"http", "socketserver", "webbrowser"} <= top
    assert top <= set(sys.stdlib_module_names) | {"__future__"}, top - set(sys.stdlib_module_names)
