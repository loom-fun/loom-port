"""What `port` shows on a terminal: one line per step with a weaving mascot while it runs, the kernel coverage, and the
serve commands at the end; every detail (the plain [n] lines, Hugging Face warnings, tracebacks) goes to WORK/port.log,
which a failure points to.

Not a terminal (a pipe, a file, regress's logs), or LOOM_PORT_PLAIN=1: the plain [n] lines on stdout, as before."""
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback


def _vt_ok(stream):
    """Whether STREAM is a terminal that takes ANSI escapes (switched on in the Windows console when needed)."""
    if not (hasattr(stream, "isatty") and stream.isatty()) or os.environ.get("TERM") == "dumb":
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(mode.value & 4) or bool(k32.SetConsoleMode(h, mode.value | 4))   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:  # noqa: BLE001
        return False


def _unicode_ok(stream):
    try:
        "▚▞°▽✓✗•─╭".encode(stream.encoding or "ascii")
        return True
    except (LookupError, UnicodeEncodeError):
        return False


class _Log:
    """A text stream into the log: buffered until the log file exists (the work directory is made a few steps in)."""

    def __init__(self):
        self.path, self.f, self.buf, self.lock = None, None, [], threading.Lock()

    def attach(self, path):
        with self.lock:
            self.path = path
            self.f = open(path, "w", encoding="utf-8", errors="replace")
            self.f.write("".join(self.buf))
            self.f.flush()
            self.buf = []

    def write(self, s):
        with self.lock:
            if self.f:
                self.f.write(s)
                self.f.flush()
            else:
                self.buf.append(s)
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"

    def ensure(self):
        """The log's path, writing it to the temp directory when it never got its work directory."""
        if not self.path:
            self.attach(os.path.join(tempfile.gettempdir(), "loom-port.log"))
        return self.path


class Fancy:
    TICK = 0.08
    TRACK = 22

    def __init__(self, out):
        self.out, self.log = out, _Log()
        self.uni, self.color = _unicode_ok(out), "NO_COLOR" not in os.environ
        self.lock, self.stop_evt, self.thread = threading.Lock(), threading.Event(), None
        self.title, self.tag_, self.t0, self.start = None, "", 0.0, time.time()
        self.saved, self.notes = None, []

    # -- styling --
    def c(self, code, s):
        return f"\x1b[{code}m{s}\x1b[0m" if self.color else s

    def ok_mark(self):
        return self.c("32;1", "✓" if self.uni else "+")

    def bad_mark(self):
        return self.c("31;1", "✗" if self.uni else "x")

    def warn_mark(self):
        return self.c("33;1", "!")

    def bullet(self):
        return "•" if self.uni else "*"

    def width(self):
        return max(40, shutil.get_terminal_size((100, 24)).columns)

    def emit(self, s=""):
        with self.lock:
            self.out.write("\r\x1b[2K" + s + "\n")
            self.out.flush()

    # -- the mascot: a shuttle that weaves the track, back and forth, a new pattern and color each pass --
    def _frame(self, n):
        w = self.TRACK
        passes, pos = divmod(n, w)
        right = passes % 2 == 0
        p = pos if right else w - 1 - pos
        weave = "▚▞" if self.uni else "/\\"
        colors = ("31", "33", "35", "36", "34", "32")
        cells = []
        for i in range(w):
            done_now = i < p if right else i > p
            k = passes if done_now else passes - 1   # the pass that last went over cell i
            if k < 0:
                cells.append(self.c("2", "·" if self.uni else "."))
            else:
                cells.append(self.c(colors[k % len(colors)], weave[(i + k) % 2]))
        if self.uni:
            face = "-▽-" if n % 37 in (0, 1) else "°▽°"
            body = (f"\\({face})/" if (n // 3) % 2 else f"/({face})\\")
        else:
            face = "-.-" if n % 37 in (0, 1) else "o.o"
            body = (f"\\({face})/" if (n // 3) % 2 else f"/({face})\\")
        return "".join(cells[:p]) + self.c("1", body) + "".join(cells[p:])

    def _spin(self):
        n = 0
        while not self.stop_evt.wait(self.TICK):
            n += 1
            secs = time.time() - self.t0
            mascot = self._frame(n) if self.width() >= self.TRACK + len(self.title) + 24 else ""
            line = f"  {mascot}  {self.c('1', self.title)}{self.c('2', '…' if self.uni else '...')}"
            line += self.c("2", f"  {secs:.0f}s") if secs >= 2 else ""
            with self.lock:
                self.out.write("\r\x1b[2K" + line)
                self.out.flush()

    def _halt(self):
        if self.thread:
            self.stop_evt.set()
            self.thread.join()
            self.thread = None

    # -- the API port.py uses --
    def begin(self, repo):
        self.saved = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = self.log   # stray prints (hf.py's candidates) and Hugging Face warnings: the log
        import logging
        for lg in [logging.getLogger()] + [lg for lg in logging.Logger.manager.loggerDict.values()
                                           if isinstance(lg, logging.Logger)]:
            for h in lg.handlers:
                if isinstance(h, logging.StreamHandler) and h.stream in self.saved:
                    h.setStream(self.log)
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        self.out.write("\x1b[?25l")   # no cursor under the mascot
        self.emit()
        self.emit(f"  {self.c('1;36', 'loom-port')}  {self.c('1', repo)}")
        self.emit()

    def attach(self, path):
        self.log.attach(path)

    def info(self, text):
        self.log.write(text + "\n")

    detail = info

    def step(self, title):
        self.ok()
        self.title, self.tag_, self.t0 = title, "", time.time()
        self.stop_evt.clear()
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def tag(self, text):
        self.tag_ = text

    def ok(self, tag=None):
        if not self.title:
            return
        self._halt()
        tag = self.tag_ if tag is None else tag
        secs = time.time() - self.t0
        took = self.c("2", f"  {secs:.0f}s") if secs >= 2 else ""
        room = self.width() - 4 - 24 - (6 if took else 0) - 1
        if len(tag) > room:
            tag = tag[:max(0, room - 1)] + ("…" if self.uni else "~")
        self.emit(f"  {self.ok_mark()} {self.title:<24}{self.c('2', tag)}{took}")
        self.title = None
        self._flush_notes()

    def note(self, text, warn=False):
        """A line under the current step's (shown when it completes)."""
        self.notes.append(f"      {self.warn_mark() + ' ' if warn else ''}{self.c('33' if warn else '2', text)}")
        if not self.title:
            self._flush_notes()

    def _flush_notes(self):
        for n in self.notes:
            self.emit(n)
        self.notes = []

    def coverage(self, s):
        self.ok()
        bw = 20
        new = max(1, round(bw * s["new"])) if s["new"] else 0
        regen = max(1, round(bw * s["regen"])) if s["regen"] else 0
        have = bw - regen - new
        block = "█" if self.uni else "#"
        bar = self.c("32", block * have) + self.c("33", block * regen) + self.c("31", block * new)
        dot = " · " if self.uni else " | "
        legend = (self.c("32", f"{100 * s['have']:.0f}% validated") + dot
                  + self.c("33", f"{100 * s['regen']:.0f}% re-specialized") + dot
                  + self.c("31" if s["new"] else "2", f"{100 * s['new']:.0f}% new"))
        mark = self.ok_mark() if not s["new"] else self.warn_mark()
        plain_legend = re.sub(r"\x1b\[[0-9;]*m", "", legend)
        if self.width() >= 4 + 24 + bw + 2 + len(plain_legend):
            self.emit(f"  {mark} {'Kernel coverage':<24}{bar}  {legend}")
        else:
            self.emit(f"  {mark} Kernel coverage")
            self.emit(f"      {bar}")
            self.emit(f"      {legend}")
        for u in s["new_units"][:5]:
            self.emit(f"      {self.c('31', self.bullet())} {self.c('2', 'new: ' + str(u))}")

    def fail(self, text, short=None, items=()):
        """Stop: the current step gets a ✗, SHORT (else TEXT's first line) and ITEMS under it, and where the log is."""
        self.info(text)
        self._halt()
        title = self.title or "loom-port"
        self.title = None
        secs = time.time() - self.t0
        self.emit(f"  {self.bad_mark()} {self.c('1', title)}" + (self.c("2", f"  {secs:.0f}s") if secs >= 2 else ""))
        self._flush_notes()
        width = self.width() - 10
        msg = short or (text.strip().splitlines()[0] if text.strip() else "failed")
        self.emit(f"      {self.c('31', msg[:width])}")
        items = list(items)
        for it in items[:6]:
            self.emit(f"        {self.bullet()} {str(it)[:width - 2]}")
        if len(items) > 6:
            more = f"{'…' if self.uni else '...'} and {len(items) - 6} more"
            self.emit(f"        {self.c('2', more)}")
        self.emit()
        self.emit(f"      {self.c('2', 'Details:')} {_short(self.log.ensure())}")
        self.emit()
        self.end()
        sys.exit(1)

    def done(self, name, pkg, serve):
        """The summary: the package, the log, and how to serve it. serve: {gpu, other_gpu, size, ready, cmds} or a reason."""
        self.ok()
        total = time.time() - self.start
        rule = self.c("2", ("─" if self.uni else "-") * min(self.width() - 4, 72))
        self.emit()
        self.emit(f"  {rule}")
        self.emit(f"  {self.ok_mark()} {self.c('1;32', name)} {self.c('1', 'is ready for Loom')}  {self.c('2', f'({total:.0f}s)')}")
        self.emit(f"  {rule}")
        self.emit()
        self.emit(f"    {self.c('2', 'Package')}  {_short(pkg)}")
        self.emit(f"    {self.c('2', 'Log    ')}  {_short(self.log.ensure())}")
        self.emit()
        if isinstance(serve, str):
            self.emit(f"    {self.warn_mark()} {self.c('33', serve)}")
            self.emit()
            self.end()
            return
        self.emit(f"  {self.c('1', 'Serve it on ' + serve['gpu'])}"
                  + (self.c("2", "   (--gpu <name> targets another GPU)") if serve["other_gpu"] else ""))
        self.emit()
        n = 1
        pip = 'pip install "hrx-loom[hf]==0.2.0"'
        self.emit(f"    {self.c('1;36', f'{n}.')} Install Loom 0.2.0 {self.c('2', '(once)')}")
        self.emit(f"       {self.c('1', pip)}")
        self.emit()
        cmds = serve["cmds"]
        if len(cmds) == 2:
            n += 1
            self.emit(f"    {self.c('1;36', f'{n}.')} Fetch the weights "
                      + self.c("2", f"({serve['size']:.1f} GB, or reused from the Hugging Face cache; a rerun takes a second)"))
            self.emit(f"       {self.c('1', cmds[0])}")
            self.emit()
        n += 1
        self.emit(f"    {self.c('1;36', f'{n}.')} Serve it")
        self.emit(f"       {self.c('1', cmds[-1])}")
        self.emit()
        self.end()

    def end(self):
        self._halt()
        if self.saved:
            sys.stdout, sys.stderr = self.saved
            self.saved = None
        with self.lock:
            self.out.write("\x1b[?25h")
            self.out.flush()


class Plain:
    """The plain output: the [n] lines and exits as they always were."""

    def begin(self, repo):
        pass

    def attach(self, path):
        pass

    def info(self, text):
        print(text)

    def detail(self, text):
        pass

    def step(self, title):
        pass

    def tag(self, text):
        pass

    def ok(self, tag=None):
        pass

    def note(self, text, warn=False):
        pass

    def coverage(self, s):
        pass

    def fail(self, text, short=None, items=()):
        sys.exit(text)

    def done(self, name, pkg, serve):
        pass

    def end(self):
        pass


def _short(path):
    here = os.path.join(os.getcwd(), "")
    return os.path.relpath(path) if path.startswith(here) else path


def make(stream=None):
    stream = stream or sys.stdout
    if os.environ.get("LOOM_PORT_PLAIN") or not _vt_ok(stream):
        return Plain()
    return Fancy(stream)


def run(ui, fn):
    """FN() with UI: an unexpected error, a sys.exit(message) of a helper, or Ctrl+C ends on a ✗ pointing to the log."""
    if isinstance(ui, Plain):
        return fn()
    try:
        fn()
    except KeyboardInterrupt:
        ui.fail("interrupted (Ctrl+C)")
    except SystemExit as ex:
        if ex.code in (None, 0) or isinstance(ex.code, int):
            ui.end()
            raise
        ui.fail(str(ex.code))
    except Exception as ex:  # noqa: BLE001
        ui.info(traceback.format_exc())
        kind = type(ex).__name__
        ui.fail(f"{kind}: {ex}", {
            "GatedRepoError": "The repository is gated on Hugging Face: accept its terms, then set HF_TOKEN",
            "RepositoryNotFoundError": "Repository not found on Hugging Face (misspelled, private, or gated?)",
            "RevisionNotFoundError": "That revision does not exist in the repository",
        }.get(kind))
    finally:
        ui.end()
