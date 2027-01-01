'''
 *
 *      test_tty_safety.py
 *      Terminal input defence: the caret-M retry loop under a broken tty.
 *
 *      2026/9/25 By GoutouStdio
 *      Copyright (C) 2022-2026 GoutouStdio, based on the MIT license.
 *
 */
'''

from tests.support import REPO as REPO_ROOT

import io
import os
import signal
import pathlib
import sys

import pytest

from tests.support import SRC

REPO = REPO_ROOT

import ttyutil  # noqa: E402
import hotreset_env  # noqa: E402


# CRLF, bare CR and LF all read back as one line, and extra CRs leave no newline behind.
def test_read_line_normalizes_carriage_returns(monkeypatch):
    # CRLF, bare CR and LF all read back as the same content
    for payload, want in (("y\r\n", "y"), ("y\r", "y"), ("y\n", "y"), ("y", "y")):
        monkeypatch.setattr("builtins.input", lambda p="": payload)
        assert ttyutil.read_line() == want, payload
    # Extra bare CRs must not leave a newline behind
    monkeypatch.setattr("builtins.input", lambda p="": "y\r\r\r")
    assert ttyutil.read_line() == "y"


# Only trailing line noise is stripped; leading spaces are part of the answer.
def test_read_line_preserves_leading_whitespace(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda p="": "  a b  \n")
    assert ttyutil.read_line() == "  a b"


# EOF must propagate: the launcher relies on it to detect a non-interactive session, so swallowing it would hang the boot.
def test_read_line_propagates_eof(monkeypatch):
# input() stand-in reporting a closed stdin.
    def _boom(p=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", _boom)
    try:
        ttyutil.read_line()
    except EOFError:
        return
    raise AssertionError("EOFError 应上抛而不是被吞掉")


# An empty line means the default, whichever way that default points.
def test_read_choice_empty_input_uses_default(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda p="": "\n")
    assert ttyutil.read_choice("?", default="n") == "n"
    monkeypatch.setattr("builtins.input", lambda p="": "\n")
    assert ttyutil.read_choice("?", default="y") == "y"


# Core regression: the ^M a broken tty echoes back must not count as invalid input, and the default must win instead.
def test_read_choice_accepts_carets_as_yes(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda p="": "^\r\r\rM\r")
    # ^M is not a valid choice, but after normalising it must not trigger a retry storm
    out = ttyutil.read_choice("?", default="n", max_retries=3)
    assert out == "n"


# Repeatedly invalid input gives up at the retry cap, so a bad terminal cannot flood the screen.
def test_read_choice_retry_limit_stops_spam(monkeypatch, capsys):
    calls = []

# input() stand-in that always feeds the broken-tty caret stream, counting the prompts it received.
    def _bad(p=""):
        calls.append(p)
        return "^\r\rM\r"

    monkeypatch.setattr("builtins.input", _bad)
    assert ttyutil.read_choice("?", default="n", max_retries=3) == "n"
    assert len(calls) <= 4, f"重试次数应受限，实际 {len(calls)}"
    captured = capsys.readouterr()
    assert captured.out.count("无效输入") <= 3, "无效提示刷屏"


# A stdin that is not a terminal is reported as such instead of being poked with termios calls.
def test_ensure_sane_tty_noop_on_non_tty(monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert ttyutil.ensure_sane_tty() is False


# ensure_sane_tty reports success or failure but must never propagate an exception to the caller.
def test_ensure_sane_tty_never_raises():
    assert ttyutil.ensure_sane_tty() in (True, False)


# printk.confirm still has to work when ttyutil cannot be imported, for instance on a stripped-down host.
def test_confirm_falls_back_when_ttyutil_is_missing(monkeypatch):
    import builtins
    import printk
    monkeypatch.setitem(sys.modules, "ttyutil", None)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "y")
    assert printk.confirm("继续") is True


# ---- integration level: source locks that stop anyone deleting the backstops ----

# Regression lock: the launcher restores the tty and asks for the slot through the capped reader, never a bare input().
def test_launcher_uses_hardened_choice():
    src = (REPO / "launcher.py").read_text(encoding="utf-8")
    assert "ensure_sane_tty" in src, "launcher 启动时必须恢复终端"
    assert "read_choice" in src, "槽位询问必须用带上限的读法，不能裸 input"
    assert "max_retries" in src


# Regression lock: the curses UI restores terminal modes through an atexit hook, so a crash cannot leave the user's shell broken.
def test_tui_restores_terminal_on_exit():
    src = (REPO / "src" / "tui.py").read_text(encoding="utf-8")
    assert "atexit" in src, "curses 退出必须有 atexit 兜底"
    assert "_restore_terminal" in src


# Regression lock: the forked child restores the shared tty before os._exit, which never runs atexit.
def test_fork_child_restores_terminal_before_exit():
    src = (REPO / "src" / "forkexec.py").read_text(encoding="utf-8")
    i = src.index("os._exit(code)")
    # The restore must come before os._exit, which never runs atexit
    head = src[:i]
    assert "ensure_sane_tty" in head, "子进程 os._exit 前必须恢复共享 tty"
    assert head.rindex("ensure_sane_tty") > head.rindex("finally:")


# Regression lock: printk's own confirm must carry a retry cap.
def test_printk_confirm_has_retry_limit():
    src = (REPO / "src" / "printk.py").read_text(encoding="utf-8")
    assert "max_retries" in src


# save_tty/restore_tty put back the exact termios snapshot rather than stty's preset.
@pytest.mark.skipif(os.name != "posix", reason="POSIX termios only")
def test_save_and_restore_tty_restores_exact_flags():
    import pty
    import termios
    master, slave = pty.openpty()
    try:
        original = termios.tcgetattr(slave)

        class _Stream:
            def fileno(self):
                return slave

        monkeypatch_state = ttyutil._SAVED_TTY
        try:
            ttyutil._SAVED_TTY = None
            assert ttyutil.save_tty(_Stream()) is True
            dirty = termios.tcgetattr(slave)
            dirty[0] &= ~termios.ICRNL
            dirty[3] &= ~termios.ECHO
            termios.tcsetattr(slave, termios.TCSANOW, dirty)
            assert ttyutil.restore_tty() is True
            assert termios.tcgetattr(slave) == original
        finally:
            ttyutil._SAVED_TTY = monkeypatch_state
    finally:
        os.close(master)
        os.close(slave)


# The interactive shell ignores job-control signals and handles SIGINT without
# killing itself; the supervisor ignores SIGINT/SIGQUIT/SIGTSTP.
@pytest.mark.skipif(os.name != "posix", reason="POSIX signals only")
def test_shell_and_supervisor_signal_dispositions():
    import signal
    saved_shell = hotreset_env.configure_shell_signals()
    try:
        assert signal.getsignal(signal.SIGQUIT) is signal.SIG_IGN
        assert signal.getsignal(signal.SIGTSTP) is signal.SIG_IGN
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        hotreset_env._restore_signals(saved_shell)

    saved_supervisor = hotreset_env.configure_supervisor_signals()
    try:
        for signame in ("SIGINT", "SIGQUIT", "SIGTSTP"):
            assert signal.getsignal(getattr(signal, signame)) is signal.SIG_IGN
    finally:
        hotreset_env._restore_signals(saved_supervisor)


# End-to-end PTY check: real signals and a dirtied terminal are both cleaned up on exit.
@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX pty only")
def test_shell_signals_and_tty_restored_in_real_pty(tmp_path):
    import fcntl
    import pty
    import select
    import subprocess
    import termios
    import time

    master, slave = pty.openpty()
    initial_attrs = termios.tcgetattr(slave)
    script = (
        "import sys, ttyutil, hotreset_env\n"
        "ttyutil.save_tty()\n"
        "hotreset_env.configure_shell_signals()\n"
        "sys.stdout.write('READY\\n'); sys.stdout.flush()\n"
        "while True:\n"
        "    try:\n"
        "        line = sys.stdin.readline()\n"
        "        if not line:\n"
        "            break\n"
        "        sys.stdout.write('GOT:' + line); sys.stdout.flush()\n"
        "    except KeyboardInterrupt:\n"
        "        sys.stdout.write('INT\\n'); sys.stdout.flush()\n"
        "    except OSError:\n"
        "        break\n"
    )
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True)
    try:
        deadline = time.time() + 10
        data = b""
        while b"READY" not in data and time.time() < deadline:
            r, _, _ = select.select([master], [], [], 0.2)
            if r:
                data += os.read(master, 4096)
        assert b"READY" in data

        os.kill(proc.pid, signal.SIGQUIT)
        os.kill(proc.pid, signal.SIGTSTP)
        os.kill(proc.pid, signal.SIGINT)
        # Wait for the interrupted readline to unwind before writing a new line,
        # because a Ctrl+C readline intentionally discards its partial buffer.
        deadline = time.time() + 10
        while b"INT\r\n" not in data and time.time() < deadline:
            r, _, _ = select.select([master], [], [], 0.2)
            if r:
                data += os.read(master, 4096)
        assert b"INT" in data, data

        dirty = termios.tcgetattr(slave)
        dirty[3] &= ~termios.ECHO
        dirty[0] &= ~termios.ICRNL
        termios.tcsetattr(slave, termios.TCSANOW, dirty)
        os.write(master, b"alive\n")
        deadline = time.time() + 10
        while b"GOT:alive" not in data and time.time() < deadline:
            r, _, _ = select.select([master], [], [], 0.2)
            if r:
                data += os.read(master, 4096)
        assert b"GOT:alive" in data, data
        assert proc.poll() is None
        # Clean exit via normal SystemExit runs atexit -> restore_tty.
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 143
        assert termios.tcgetattr(slave) == initial_attrs
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if master >= 0:
            os.close(master)
        os.close(slave)
