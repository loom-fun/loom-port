"""Runs a generator script inside this interpreter the way `subprocess.run([python, script, *args], env=ENV)` would.

The script runs as __main__ with sys.argv [script, *args], os.environ = ENV, sys.path as a fresh interpreter starts it
(its own directory first) and fresh copies of every loom_port module: several read the environment when imported
(gen_draft, mv_rows, the flash2 passes), so a nested run must not see its caller's. Everything is restored afterwards.
What saves the time is the interpreter start and the third-party imports (numpy, gguf), which stay loaded.
Standard library only.
"""
import contextlib
import io
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # loom_port/


def _ours(path):
    return bool(path) and os.path.abspath(path).startswith(ROOT + os.sep)


def run(script, args=(), env=None, capture=False):
    """Runs SCRIPT; returns what it printed when CAPTURE (else its output goes to this process's stdout). A non-zero
    sys.exit raises SystemExit, any other failure its exception, as check=True would fail the caller."""
    saved_env, saved_argv, saved_path = dict(os.environ), sys.argv[:], sys.path[:]
    stash = {k: m for k, m in sys.modules.items() if _ours(getattr(m, "__file__", None))}
    for k in stash:
        del sys.modules[k]
    buf = io.StringIO()
    try:
        os.environ.clear()
        os.environ.update(saved_env if env is None else env)
        sys.argv = [script, *map(str, args)]
        sys.path[:] = [os.path.dirname(os.path.abspath(script))] + [p for p in saved_path if p and not _ours(p)]
        with contextlib.redirect_stdout(buf) if capture else contextlib.nullcontext():
            try:
                runpy.run_path(script, run_name="__main__")
            except SystemExit as e:
                if e.code not in (None, 0):
                    raise
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        sys.argv[:] = saved_argv
        sys.path[:] = saved_path
        for k in [k for k, m in sys.modules.items() if _ours(getattr(m, "__file__", None))]:
            del sys.modules[k]
        sys.modules.update(stash)
    return buf.getvalue()
