from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from main_verifier import _agent_processes, _copy_snapshot, _stop_untrusted  # noqa: E402


def test_cleanup_kills_detached_agent_descendants(tmp_path: Path):
    try:
        agent = pwd.getpwnam("agent")
    except KeyError:
        pytest.skip("the generic materializer test image has no untrusted agent user")
    pid_path = Path("/tmp") / f"agbench-detached-{os.getpid()}.pid"
    pid_path.unlink(missing_ok=True)
    code = (
        "import os,time; child=os.fork(); "
        "child and os._exit(0); os.setsid(); "
        f"open({str(pid_path)!r},'w').write(str(os.getpid())); time.sleep(60)"
    )

    def demote():
        os.setgid(agent.pw_gid)
        os.setuid(agent.pw_uid)

    parent = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True, preexec_fn=demote
    )
    parent.wait(timeout=5)
    deadline = time.monotonic() + 5
    while not pid_path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pid_path.exists()

    _stop_untrusted(agent.pw_uid, parent.pid)

    assert _agent_processes(agent.pw_uid) == []
    pid_path.unlink(missing_ok=True)


def test_snapshot_copy_rejects_special_files(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    os.mkfifo(source / "pipe")
    with pytest.raises(ValueError, match="non-regular"):
        _copy_snapshot(source, tmp_path / "snapshot")


@pytest.mark.parametrize("failure", ["timeout", "invalid_output"])
def test_invalid_submission_uses_shared_report_schema(tmp_path, monkeypatch, failure):
    import main_verifier
    from scoring import REPORT_SCHEMA

    output = tmp_path / "results"
    sealed = tmp_path / "sealed"
    empty = tmp_path / "empty"
    empty.mkdir()

    def run_submission(*args):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("infer.sh", 1)
        return empty  # Missing both required top-level entries.

    monkeypatch.setattr(sys, "argv", ["verifier", "--input", str(tmp_path),
                                    "--submission", str(empty), "--sealed", str(sealed),
                                    "--output", str(output), "--no-wait"])
    monkeypatch.setattr(main_verifier, "validate_input", lambda path: (None, ["example"]))
    monkeypatch.setattr(main_verifier, "run_submission", run_submission)
    monkeypatch.setattr(pwd, "getpwnam", lambda name: pwd.getpwuid(os.getuid()))
    monkeypatch.setattr(os, "chown", lambda *args: None)
    main_verifier.main()

    report = json.loads((output / "report.json").read_text())
    reward = json.loads((output / "reward.json").read_text())
    assert report["schema"] == REPORT_SCHEMA
    assert report["status"] == "invalid_submission"
    assert report["error"].startswith("TimeoutExpired:" if failure == "timeout" else "ValueError:")
    assert report["score"] == reward["reward"] == 0
    assert reward["invalid_submission"] == 1
    assert not sealed.exists() and not (tmp_path / "READY").exists()
