"""start.sh readiness wait, run against a copy of the script and a fake server."""

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

if sys.platform == "win32" or not shutil.which("bash") or not shutil.which("curl"):
    pytest.skip("needs bash and curl on a POSIX system", allow_module_level=True)

FAKE_SERVER = '''\
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

if "--help" in sys.argv:
    sys.exit(0)

port = int(sys.argv[sys.argv.index("--port") + 1])
with open(os.environ["FAKE_PID_FILE"], "w") as f:
    f.write(str(os.getpid()))

die_after = os.environ.get("FAKE_DIE_AFTER")
if die_after:
    time.sleep(float(die_after))
    sys.exit(3)

time.sleep(float(os.environ.get("FAKE_READY_AFTER", "0")))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


server = HTTPServer(("127.0.0.1", port), Handler)
server.timeout = 0.2
deadline = time.time() + float(os.environ.get("FAKE_SERVE_FOR", "2"))
while time.time() < deadline:
    server.handle_request()
with open(os.environ["FAKE_DONE_FILE"], "w") as f:
    f.write("done")
sys.exit(0)
'''


@pytest.fixture
def sandbox(tmp_path):
    shutil.copy(Path(__file__).parents[1] / "start.sh", tmp_path / "start.sh")
    (tmp_path / "fake_server.py").write_text(FAKE_SERVER)
    py = tmp_path / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text('#!/usr/bin/env bash\nexec "$REAL_PYTHON" "$FAKE_SERVER" "$@"\n')
    py.chmod(0o755)
    opener = tmp_path / "bin" / "open"
    opener.parent.mkdir()
    opener.write_text('#!/usr/bin/env bash\necho "$@" >> "$FAKE_OPEN_LOG"\n')
    opener.chmod(0o755)

    pid_file = tmp_path / "server.pid"
    yield tmp_path
    # Cleanup even when an assertion failed.
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), 9)
        except (ProcessLookupError, ValueError):
            pass


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(sandbox, args, **env_extra):
    base = {k: v for k, v in os.environ.items() if not k.startswith("GUJUSUB_")}
    env = {
        **base,
        "PATH": f"{sandbox / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "REAL_PYTHON": sys.executable,
        "FAKE_SERVER": str(sandbox / "fake_server.py"),
        "FAKE_PID_FILE": str(sandbox / "server.pid"),
        "FAKE_OPEN_LOG": str(sandbox / "open.log"),
        "FAKE_DONE_FILE": str(sandbox / "server.done"),
        **{k: str(v) for k, v in env_extra.items()},
    }
    return subprocess.run(
        ["bash", str(sandbox / "start.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _run_open(sandbox, port, **env_extra):
    return _run(sandbox, ["--open", "--keep-port", "--port", str(port)], **env_extra)


def _open_log(sandbox):
    log = sandbox / "open.log"
    return log.read_text() if log.exists() else ""


def test_open_waits_then_opens_browser(sandbox):
    port = _free_port()
    r = _run_open(sandbox, port, FAKE_READY_AFTER=1.5, FAKE_SERVE_FOR=2)
    assert r.returncode == 0, r.stderr
    assert "ready" in r.stdout
    log = _open_log(sandbox)
    assert f"http://localhost:{port}/\n" in log
    assert f"http://localhost:{port}/display" in log


def test_progress_note_while_waiting(sandbox):
    port = _free_port()
    r = _run_open(
        sandbox,
        port,
        GUJUSUB_READY_NOTE_EVERY=1,
        FAKE_READY_AFTER=3,
        FAKE_SERVE_FOR=1,
    )
    assert r.returncode == 0, r.stderr
    assert "still starting after" in r.stdout


def test_timeout_stops_waiting_but_keeps_the_server(sandbox):
    port = _free_port()
    r = _run_open(
        sandbox, port, GUJUSUB_READY_TIMEOUT=1, FAKE_READY_AFTER=3, FAKE_SERVE_FOR=1
    )
    assert r.returncode == 0, r.stderr
    assert "server not ready after 1s" in r.stderr
    assert "keeps running" in r.stderr
    assert not any(line.endswith("ready") for line in r.stdout.splitlines())
    assert _open_log(sandbox) == ""
    assert (sandbox / "server.pid").exists()
    assert (sandbox / "server.done").exists(), "server was killed at the cap"


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("GUJUSUB_READY_TIMEOUT", "soon"),
        ("GUJUSUB_READY_TIMEOUT", "-5"),
        ("GUJUSUB_READY_TIMEOUT", "99999999999999999999"),
        ("GUJUSUB_READY_NOTE_EVERY", "0"),
    ],
)
def test_rejects_bad_values(sandbox, var, value):
    port = _free_port()
    r = _run_open(sandbox, port, **{var: value})
    assert r.returncode == 1
    assert var in r.stderr
    assert not (sandbox / "server.pid").exists()


def test_bad_timeout_ignored_without_open(sandbox):
    port = _free_port()
    r = _run(
        sandbox,
        ["--keep-port", "--port", str(port)],
        GUJUSUB_READY_TIMEOUT="soon",
        FAKE_SERVE_FOR=0,
    )
    assert r.returncode == 0, r.stderr


def test_missing_curl_fails_before_starting(sandbox):
    port = _free_port()
    bare = sandbox / "barebin"
    bare.mkdir()
    (bare / "open").symlink_to(sandbox / "bin" / "open")
    (bare / "dirname").symlink_to(shutil.which("dirname"))
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GUJUSUB_")},
        "PATH": str(bare),
        "REAL_PYTHON": sys.executable,
        "FAKE_SERVER": str(sandbox / "fake_server.py"),
        "FAKE_PID_FILE": str(sandbox / "server.pid"),
        "FAKE_OPEN_LOG": str(sandbox / "open.log"),
        "FAKE_DONE_FILE": str(sandbox / "server.done"),
    }
    r = subprocess.run(
        [
            shutil.which("bash"),
            str(sandbox / "start.sh"),
            "--open",
            "--keep-port",
            "--port",
            str(port),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1
    assert "curl is required" in r.stderr
    assert not (sandbox / "server.pid").exists()


def test_server_exit_before_ready_fails(sandbox):
    port = _free_port()
    r = _run_open(sandbox, port, FAKE_DIE_AFTER=1)
    assert r.returncode == 1
    assert "server exited before becoming ready" in r.stderr


def test_help_documents_the_timeout_variable(sandbox):
    r = _run(sandbox, ["--help"])
    assert r.returncode == 0, r.stderr
    assert "GUJUSUB_READY_TIMEOUT" in r.stdout
    assert "keep waiting while the server runs)" in r.stdout
    assert "set -euo" not in r.stdout
