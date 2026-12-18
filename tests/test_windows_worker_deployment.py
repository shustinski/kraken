"""Exercise the Windows agent scripts without registering tasks or contacting a server."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from kraken_agent.compute_daemon import DaemonProfile

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell and DPAPI")
ROOT = Path(__file__).resolve().parents[1]


def run_script(tmp_path, commands):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TEST_HOME=str(tmp_path), TEST_PYTHON=sys.executable)
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference='Stop'\n" + commands],
        env=env,
        cwd=ROOT / "deploy/windows",
        timeout=30,
        capture_output=True,
        check=True,
    )


def test_install_creates_readable_protected_profile_and_logon_trigger(tmp_path):
    run_script(
        tmp_path,
        r"""
function New-ScheduledTaskAction { 'action' }
function New-ScheduledTaskPrincipal { 'principal' }
function New-ScheduledTaskTrigger { param([switch]$AtLogOn, $User) if ($AtLogOn -and $User) { 'logon' } }
function New-ScheduledTaskSettingsSet { 'settings' }
function Register-ScheduledTask { param($Trigger) if ($Trigger -ne 'logon') { throw 'No trigger' } }
& .\setup-service.ps1 -Plugin neuralimage -ServerUrl http://localhost:8080 -NoStart -Token test-only -PythonExe $env:TEST_PYTHON -KrakenHome $env:TEST_HOME
""",
    )
    profile = DaemonProfile.load(tmp_path / "compute/neuralimage/profile.json", "neuralimage")
    assert profile.token_file.read_bytes().startswith(b"KRAKEN-DPAPI-1\0")
    assert profile.token() == "test-only"


def test_protection_failure_never_writes_plaintext_or_profile(tmp_path):
    run_script(
        tmp_path,
        r"""
function Register-ScheduledTask { throw 'Unexpected registration' }
$env:PYTHONPATH = $env:TEST_HOME
Set-Content -LiteralPath "$env:TEST_HOME\kraken_server.py" -Value "raise ImportError('test')"
try {
    & .\setup-service.ps1 -Plugin contour -ServerUrl http://localhost:8080 -NoStart -Token test-only -PythonExe $env:TEST_PYTHON -KrakenHome $env:TEST_HOME
}
catch { if ($_.Exception.Message -like '*Could not protect*') { exit 0 }; throw }
throw 'Unexpected success'
""",
    )
    assert not (tmp_path / "compute/worker.token").exists()
    assert not (tmp_path / "compute/contour/profile.json").exists()


def test_single_plugin_cannot_purge_shared_data(tmp_path):
    run_script(
        tmp_path,
        r"""
function Unregister-ScheduledTask { throw 'Must reject before changing tasks' }
try { & .\uninstall.ps1 -Plugin contour -PurgeData -KrakenHome $env:TEST_HOME }
catch { if ($_.Exception.Message -like '*cannot be combined*') { exit 0 }; throw }
throw 'Unexpected success'
""",
    )


def test_worker_drains_both_pipes_before_exit(tmp_path):
    (tmp_path / "profile.json").write_text("{}", encoding="utf-8")
    (tmp_path / "kraken_agent.py").write_text(
        "import sys, pathlib\n"
        "sys.stdout.buffer.write(b'a' * 500000)\n"
        "sys.stderr.buffer.write(b'b' * 500000)\n"
        "pathlib.Path('run/worker-contour.stopped').touch()\n",
        encoding="utf-8",
    )
    run_script(
        tmp_path,
        r"""
& .\worker-daemon.ps1 -Command run -Plugin contour -Profile "$env:TEST_HOME\profile.json" -PythonExe $env:TEST_PYTHON -KrakenHome $env:TEST_HOME
""",
    )
    assert next((tmp_path / "logs").glob("*.out.log")).stat().st_size == 500000
    assert next((tmp_path / "logs").glob("*.err.log")).stat().st_size == 500000
