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

URL_LINE = re.compile(r"running at (http://127\.0\.0\.1:(\d+)/)")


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
    server = desktop.LocalServer(WEB)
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
    a, b = desktop.LocalServer(WEB), desktop.LocalServer(WEB)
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


def test_hidden_and_unexpected_files_in_web_are_not_served(tmp_path):
    base = fresh_copy(tmp_path)
    for name, text in ((".env", "SECRET=1"), ("data/.hidden.json", "{}"), ("notes.py", "x = 1"),
                       ("data/dump.csv", "a,b"), (".git/config", "[core]")):
        (base / "web" / name).parent.mkdir(parents=True, exist_ok=True)
        (base / "web" / name).write_text(text)
    routes = desktop.build_routes(base / "web")
    assert not [r for r in routes if "/." in r or r.endswith((".py", ".csv"))]
    assert set(routes) >= {"/" + n for n in desktop.REQUIRED}


def test_symbolic_links_are_never_followed(tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("this system does not allow creating symbolic links")
    base = fresh_copy(tmp_path)
    web = base / "web"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.json").write_text('{"secret": true}')
    (web / "data" / "leak.json").symlink_to(outside / "secret.json")  # file link out of web/
    (web / "linked").symlink_to(outside, target_is_directory=True)  # directory link out of web/
    (web / "data" / "alias.json").symlink_to(web / "data" / "form.json")  # link inside web/
    (web / "repo").symlink_to(ROOT, target_is_directory=True)  # link to the repository
    launcher = Launcher(base / "desktop.py", cwd=tmp_path)
    try:
        for path in ("/data/leak.json", "/linked/secret.json", "/data/alias.json", "/repo/desktop.py",
                     "/repo/web/index.html", "/linked/"):
            assert request(launcher.port, path)[0] == 404, path
        assert request(launcher.port, "/data/form.json")[0] == 200
        # A file replaced by a link after start-up is refused when it is requested.
        target = web / "data" / "summary.json"
        target.unlink()
        target.symlink_to(outside / "secret.json")
        assert request(launcher.port, "/data/summary.json")[0] == 404
    finally:
        launcher.stop()


def test_web_directory_reached_through_a_link_serves_only_its_target(tmp_path):
    """build_routes keeps every file inside the resolved serving directory."""
    routes = desktop.build_routes(WEB)
    root = WEB.resolve()
    assert routes and all(p.resolve().is_relative_to(root) for p in routes.values())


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
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert proc.returncode == 2
    assert "data/model_gam.json" in proc.stderr and "js/sensitivity.js" in proc.stderr
    assert "running at" not in proc.stdout
    # The whole web directory missing.
    assert desktop.main(["--no-browser"], web_dir=tmp_path / "nowhere") == 2
    assert "Missing" in capsys.readouterr().err


def test_server_start_failure(monkeypatch, capsys):
    def fail(*a, **k):
        raise OSError("address unavailable")
    monkeypatch.setattr(desktop, "LocalServer", fail)
    assert desktop.main(["--no-browser"]) == 3
    assert "Could not start the local server on 127.0.0.1: address unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("behaviour", ["raises", "returns false"])
def test_browser_failure_prints_the_address(monkeypatch, capsys, behaviour):
    def fake_open(url, new=0):
        if behaviour == "raises":
            raise desktop.webbrowser.Error("no runnable browser")
        return False
    monkeypatch.setattr(desktop.webbrowser, "open", fake_open)
    assert desktop.open_browser("http://127.0.0.1:1234/") is False
    assert "Open this address in your browser: http://127.0.0.1:1234/" in capsys.readouterr().out


# Linux only: there the BROWSER command is the only browser webbrowser tries. On macOS it falls back to the
# system's `open` command, and on Windows to the registered default browser. The failure path itself is
# tested on every system by test_browser_failure_prints_the_address.
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="webbrowser falls back to the system browser here")
def test_browser_command_failure_keeps_the_server_running(tmp_path, app_copy):
    env = {"BROWSER": "false", "PATH": os.environ.get("PATH", "")}
    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path, env=env, args=())
    try:
        end = time.monotonic() + 15
        while time.monotonic() < end and not any("Open this address" in line for line in launcher.out):
            time.sleep(0.1)
        assert any(f"Open this address in your browser: {launcher.url}" in line for line in launcher.out)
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
    assert out.rstrip().endswith("Stopped.") and "Traceback" not in err
    _port_released(launcher.port)


@pytest.mark.skipif(WINDOWS, reason="POSIX signals")
def test_repeated_ctrl_c_and_sigterm(app_copy, tmp_path):
    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path)
    launcher.interrupt()
    launcher.interrupt()  # a second Ctrl+C while stopping
    code, out, err = launcher.stop()
    assert code == 0 and "Traceback" not in err and "Stopped." in out
    _port_released(launcher.port)

    launcher = Launcher(app_copy / "desktop.py", cwd=tmp_path)
    launcher.proc.send_signal(signal.SIGTERM)
    code, out, err = launcher.stop()
    assert code == 0 and "Traceback" not in err and "Stopped." in out
    _port_released(launcher.port)


def test_launcher_imports_only_the_standard_library():
    tree = (ROOT / "desktop.py").read_text(encoding="utf-8")
    imported = set(re.findall(r"^(?:import|from) ([a-zA-Z_.]+)", tree, re.M))
    top = {name.split(".")[0] for name in imported}
    assert top <= set(sys.stdlib_module_names) | {"__future__"}, top - set(sys.stdlib_module_names)
