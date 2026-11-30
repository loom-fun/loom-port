"""`serve ORG/REPO[:QUANT]`: port a Hugging Face GGUF, fetch its weights, and serve it with loom-serve, like `llama-server -hf`.

The package is always built here by `port` (never fetched: no published Loom package is read), once per GGUF commit, quant
and generator version, under ~/.cache/loom-next/serve/. The weights come from the Hugging Face cache (downloaded into it
when missing), and loom-serve starts with the flags the package records for this machine's GPU (pkg/info.json)."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import drafters

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = (".py", ".json", ".loom", ".md", ".sh", ".patch", ".gz")
ROOT = os.path.join(os.environ.get("LOOM_NEXT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "loom-next"), "serve")
# llama-server flags with no Loom meaning: accepted so llama.cpp command lines still work
IGNORED = {"-ngl": 1, "--n-gpu-layers": 1, "-fa": 1, "--flash-attn": 1, "-t": 1, "--threads": 1, "-c": 1, "--ctx-size": 1,
           "-np": 1, "--parallel": 1, "-b": 1, "--batch-size": 1, "-ub": 1, "--ubatch-size": 1, "--jinja": 0, "--no-mmap": 0,
           "--mlock": 0, "-cb": 0, "--cont-batching": 0, "--metrics": 0}


class Stop(Exception):
    """A friendly stop: printed as is, exit code 1."""


def step(n, text):
    print(f"\n[{n}/4] {text}", flush=True)


def note(text=""):
    print(f"      {text}", flush=True)


def gb(n):
    return f"{n / 1e9:.1f} GB"


class _Tee(io.TextIOBase):
    """stdout for port(): every line indented under the step, and kept for the stop reasons."""

    def __init__(self, out):
        self.out, self.buf, self.lines = out, "", []

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            ln, self.buf = self.buf.split("\n", 1)
            self.lines.append(ln)
            self.out.write(f"      {ln}\n")
            self.out.flush()
        return len(s)

    def flush(self):
        self.out.flush()


def generator_hash():
    """The source files of loom_next/ (pyproject's package data): a package ported by another generator version is ported again."""
    h = hashlib.sha256()
    for d, dirs, files in os.walk(HERE):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", "out"))
        for f in sorted(x for x in files if x.endswith(SOURCE) and os.path.join(d, x) != os.path.abspath(__file__)):
            p = os.path.join(d, f)
            h.update(os.path.relpath(p, HERE).replace(os.sep, "/").encode())
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()[:12]


def parse_spec(spec):
    """ORG/REPO[:QUANT] -> (repo, quant or None)."""
    repo, _, quant = spec.partition(":")
    if repo.count("/") != 1 or not all(repo.split("/")):
        raise Stop(f"'{spec}' is not a Hugging Face GGUF repo: expected ORG/REPO or ORG/REPO:QUANT "
                   "(for example bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M)")
    return repo, quant or None


def resolve(repo, revision, offline):
    """The commit REVISION of REPO is at, or None offline (or when the Hub can't be reached)."""
    if offline:
        return None
    from huggingface_hub import HfApi
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
    try:
        return HfApi().model_info(repo, revision=revision).sha
    except GatedRepoError:
        raise Stop(f"{repo} is gated on Hugging Face: accept its license on huggingface.co, then log in "
                   "(`hf auth login`) or set HF_TOKEN") from None
    except RepositoryNotFoundError:
        raise Stop(f"{repo} was not found on Hugging Face (check the name; a private repo needs HF_TOKEN)") from None
    except RevisionNotFoundError:
        raise Stop(f"{repo} has no revision '{revision}'") from None
    except Exception as ex:  # noqa: BLE001  no network: a package ported before may still serve
        note(f"can't reach Hugging Face ({type(ex).__name__}): looking for a package ported before")
        return None


def cached_port(base, quant, gen):
    """The newest package ported before for REPO/QUANT by this generator (offline), or None."""
    if not os.path.isdir(base):
        return None
    done = [os.path.join(base, d) for d in os.listdir(base)
            if d.startswith(f"{quant}-") and d.endswith(f"-{gen}") and os.path.exists(os.path.join(base, d, "serve.json"))]
    return max(done, key=os.path.getmtime) if done else None


def reason(stop):
    """port's stop line (cut at 150 characters) as one short sentence."""
    m = re.match(r"port op arch:(\S+)$", stop)
    if m:
        return f"the {m.group(1)} architecture: no model of it was validated on hardware"
    m = re.match(r"port op (\S+)$", stop)
    if m:
        return f"{m.group(1)}: no validated model has it"
    stop = re.sub(r"^generator warning: ", "", stop)
    return stop.split(" (", 1)[0].rstrip(":;, ") if " (" in stop or len(stop) >= 150 else stop


def stop_message(repo, quant, lines, why):
    """The friendly message for a port that stopped or failed, from port()'s output LINES and exit message WHY."""
    stops = list(dict.fromkeys(reason(ln.split("stop:", 1)[1].strip()) for ln in lines if ln.strip().startswith("stop:")))
    if stops:
        return "\n".join(
            [f"loom-next can't port {repo} yet: it needs things no model validated on hardware has, and loom-next "
             "stops rather than guess.", "", "What's missing:"]
            + [f"  - {s}" for s in stops]
            + ["", f"For the full breakdown: loom-next triage {repo}",
               f"llama.cpp may still run it:  llama-server -hf {repo}:{quant}"])
    m = re.match(r"(\S+): no (\S+) GGUF", why or "")
    if m:
        return f"{m.group(1)} has no {m.group(2)} GGUF. Pick another quant with {m.group(1)}:QUANT (only Q4_K_M is validated)."
    return f"Porting {repo} failed: {(why or 'no reason given').strip()}"


def port_package(repo, quant, revision, offline, rebuild):
    """Step 1: the package's work directory, ported now or found in the cache."""
    from .port import port
    gen = generator_hash()
    base = os.path.join(ROOT, repo.replace("/", "-"))
    sha = resolve(repo, revision, offline)
    if sha is None:
        work = cached_port(base, quant, gen)
        if not work:
            raise Stop(f"{repo} ({quant}) was never ported by this loom-next version, and porting needs Hugging Face "
                       "(it reads the GGUF header). Connect to the internet and try again.")
        note(f"using the package ported before: {work}")
        return work
    work = os.path.join(base, f"{quant}-{sha[:12]}-{gen}")
    if os.path.exists(os.path.join(work, "serve.json")) and not rebuild:
        note(f"already ported (commit {sha[:12]}): {os.path.join(work, 'pkg')}")
        return work
    note(f"commit {sha[:12]}, no published package read: building it from the GGUF header")
    a = argparse.Namespace(repo=repo, quant=quant, revision=sha, out=work, tokenizer=None, weights=None, unvalidated=False)
    tee, why, t0 = _Tee(sys.stdout), None, time.time()
    try:
        with contextlib.redirect_stdout(tee):
            port(a)
    except SystemExit as ex:
        why = ex.code if isinstance(ex.code, str) else f"exit code {ex.code}"
    except Exception as ex:  # noqa: BLE001
        why = f"{type(ex).__name__}: {ex}"
    if why is not None:
        shutil.rmtree(work, ignore_errors=True)
        raise Stop(stop_message(repo, quant, tee.lines, why))
    with open(os.path.join(work, "serve.json"), "w", encoding="utf-8") as f:
        json.dump({"repo": repo, "quant": quant, "commit": sha, "generator": gen}, f, indent=1)
    note(f"ported in {time.time() - t0:.0f} s")
    return work


def weight_files(work):
    """[(repo, file, revision, size, parameter link)] of every file the package reads from pkg/parameter/."""
    pj = json.load(open(os.path.join(work, "port.json"), encoding="utf-8"))
    files = [(pj["repo"], path, pj["revision"]) for path in pj["files"].values()]
    files += [(d["repo"], d["file"], d.get("revision", "main")) for d in pj.get("drafter_files", [])]
    out = []
    for repo, path, rev in files:
        name = os.path.basename(path)
        link = os.path.join(work, "pkg", "parameter", name)
        if not os.path.lexists(link):   # e.g. a projector the package does not use
            continue
        stub = os.path.join(work, name)
        out.append((repo, path, rev, os.path.getsize(stub) if os.path.exists(stub) else None, link))
    return out


def fetch_weights(work, offline):
    """Step 2: every weight file from the Hugging Face cache (downloaded into it when missing), linked into pkg/parameter/."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE
    files = weight_files(work)
    found = {}
    for repo, path, rev, size, _ in files:
        p = try_to_load_from_cache(repo, path, revision=rev)
        if isinstance(p, str) and os.path.exists(p) and (size is None or os.path.getsize(p) == size):
            found[path] = p
    missing = sum(size or 0 for repo, path, rev, size, _ in files if path not in found)
    if missing:
        os.makedirs(HF_HUB_CACHE, exist_ok=True)
        free = shutil.disk_usage(HF_HUB_CACHE).free
        if free < missing + 1e9:
            raise Stop(f"Not enough disk space for the weights: {gb(missing)} to download, {gb(free)} free in {HF_HUB_CACHE} "
                       "(set HF_HOME to a bigger drive, or free some space)")
        if offline:
            raise Stop(f"{gb(missing)} of weights are not in the Hugging Face cache, and --offline forbids downloading them")
    for repo, path, rev, size, link in files:
        name = os.path.basename(path)
        if path in found:
            p = found[path]
            note(f"{name}: found in the Hugging Face cache ({gb(os.path.getsize(p))})")
        else:
            note(f"{name}: downloading {gb(size) if size else ''} from {repo}")
            try:
                p = hf_hub_download(repo, path, revision=rev)
            except KeyboardInterrupt:
                raise
            except Exception as ex:  # noqa: BLE001
                raise Stop(f"Downloading {repo}/{path} failed: {type(ex).__name__}: {ex}") from None
            if size is not None and os.path.getsize(p) != size:
                raise Stop(f"{repo}/{path}: the downloaded file is {os.path.getsize(p)} bytes, its header says {size}")
        os.remove(link)
        real = os.path.realpath(p)
        try:
            os.symlink(real, link)
        except OSError:   # Windows without Developer Mode
            try:
                os.link(real, link)
            except OSError:
                shutil.copy(real, link)


def gpu_description():
    """What this machine's GPU is called: its gfx targets (KFD topology), rocminfo's marketing names, lspci's display lines."""
    parts = []
    for props in sorted(__import__("glob").glob("/sys/class/kfd/kfd/topology/nodes/*/properties")):
        try:
            v = int(next(ln.split()[1] for ln in open(props) if ln.startswith("gfx_target_version")))
        except (OSError, StopIteration, ValueError):
            continue
        if v:
            parts.append(f"gfx{v // 10000}{(v // 100) % 100:x}{v % 100:x}")
    for cmd in (["rocminfo"], ["lspci"]):
        if shutil.which(cmd[0]):
            try:
                o = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            parts += [ln.split(":", 1)[1].strip() for ln in o.splitlines() if "Marketing Name" in ln]
            parts += [ln for ln in o.splitlines() if re.search(r"VGA|Display|3D controller", ln) and "AMD" in ln]
    return " | ".join(dict.fromkeys(parts))


def pick_device(info, gpu):
    """(the GPU as the user reads it, quick_start) of the package for this machine's GPU, or for GPU (a device key or alias)."""
    sys.path.insert(0, os.path.join(HERE, "choices"))
    import registry
    devs = registry.devices()
    if gpu:
        key = next((k for k, d in devs.items() if gpu.lower() in [k] + [x.lower() for x in d.get("aliases", [])]), None)
        if not key:
            raise Stop(f"--gpu {gpu}: unknown GPU; known: {', '.join(devs)}")
        seen = "--gpu"
    else:
        desc = gpu_description()
        key = next((k for k, d in devs.items() if (d.get("card") or {}).get("detect")
                    and re.search(d["card"]["detect"]["pattern"], desc, re.I if "i" in d["card"]["detect"].get("flags", "") else 0)), None)
        if not key:
            raise Stop("No supported AMD GPU found on this machine" + (f" ({desc})" if desc else "")
                       + f". Supported: {', '.join(d.get('short') or k for k, d in devs.items())}. "
                       "Pass --gpu to choose one, or serve the package on another machine.")
        seen = desc.split(" | ")[0]
    name = devs[key].get("short") or key
    d = info["devices"].get(key)
    if not d:
        raise Stop(f"This package has no launch settings for {name}: the model was never sized or measured for it.")
    if d.get("state") == "unsupported" or not d.get("quick_start"):
        raise Stop(f"This model does not fit {name}.")
    return f"{name} ({seen})", d["quick_start"]


def find_loom_serve(explicit):
    cands = [explicit, os.environ.get("LOOM_SERVE"), shutil.which("loom-serve"),
             os.path.join(os.path.dirname(sys.executable), "loom-serve")]
    exe = next((c for c in cands if c and os.path.isfile(os.path.expanduser(c))), None)
    if not exe:
        raise Stop("loom-serve was not found. Install Loom 0.2.0 (Linux):  pip install \"hrx-loom[hf]==0.2.0\"\n"
                   "or point to it with --loom-serve PATH (or LOOM_SERVE).")
    return os.path.expanduser(exe)


def wait_ready(proc, url, log, timeout):
    """Poll loom-serve's /v1/models until it lists a model; -> the model ids. Stops when the process exits or TIMEOUT."""
    t0, shown = time.time(), 0
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-25:]
            raise Stop(f"loom-serve exited (code {proc.returncode}) before the model was ready. Last lines of {log}:\n"
                       + "\n".join(f"  {ln}" for ln in tail))
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as r:
                ids = [m.get("id") for m in json.load(r).get("data", [])]
            if ids:
                return ids
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if time.time() - t0 > shown + 10:
            shown += 10
            note(f"still loading ({shown} s)...")
        time.sleep(0.5)
    raise Stop(f"loom-serve did not report the model ready within {timeout} s (log: {log})")


def preflight(work, a):
    """What step 3 needs, checked before the weights download: (the GPU, the package's quick_start for it, loom-serve)."""
    info = json.load(open(os.path.join(work, "pkg", "info.json"), encoding="utf-8"))
    gpu, qs = pick_device(info, a.gpu)
    return gpu, qs, find_loom_serve(a.loom_serve)


def launch(work, a, extra, gpu, qs, exe):
    """Step 3 and 4: loom-serve with the package's flags for this GPU; returns its exit code."""
    pkg = os.path.join(work, "pkg")
    cmd = [exe, f"--model={pkg}", f"--preset={qs['preset']}", f"--device={qs['device']}", *qs["args"],
           f"--listen={a.host}:{a.port}", *extra]
    note(f"GPU: {gpu}")
    note("$ " + " ".join(f"'{c}'" if "?" in c else c for c in cmd))
    log = os.path.join(work, "loom-serve.log")
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}"
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        try:
            ids = wait_ready(proc, url, log, a.timeout)
            step(4, f"Ready: http://{a.host}:{a.port}  (model: {', '.join(ids)})")
            note(f"OpenAI-compatible API: {url}/v1/chat/completions")
            note(f"log: {log}")
            note("Ctrl+C to stop")
            return proc.wait()
        except (KeyboardInterrupt, Stop):
            if proc.poll() is None:
                if os.name == "nt":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise


def parse(argv):
    """llama-server-like arguments; anything after `--` goes to loom-serve as is."""
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    kept, ignored, i = [], [], 0
    while i < len(argv):
        flag = argv[i].split("=", 1)[0]
        n = 1 + (IGNORED.get(flag, 0) if "=" not in argv[i] else 0)
        (ignored if flag in IGNORED else kept).append(" ".join(argv[i:i + n]))
        i += n if flag in IGNORED else 1
    ap = argparse.ArgumentParser(prog="loom-next serve",
                                 description="Port a Hugging Face GGUF to Loom and serve it, like `llama-server -hf ORG/REPO`.",
                                 epilog="Arguments after -- go to loom-serve as is. llama-server flags without a Loom meaning "
                                        "(-ngl, -fa, -c, -np, --jinja, ...) are accepted and ignored.")
    ap.add_argument("spec", nargs="?", help="ORG/REPO[:QUANT] of a GGUF repo (default quant Q4_K_M)")
    ap.add_argument("-hf", "--hf-repo", dest="hf", help="same as SPEC, as llama-server spells it")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--revision", default="main", help="the GGUF repo's branch, tag or commit")
    ap.add_argument("--gpu", default=None, help="the GPU to use the package's settings for (default: detected), e.g. strix-halo")
    ap.add_argument("--loom-serve", default=None, help="the loom-serve executable (default: LOOM_SERVE, then PATH)")
    ap.add_argument("--hf-token", default=None, help="Hugging Face token (default: HF_TOKEN or `hf auth login`)")
    ap.add_argument("--offline", action="store_true", help="use only packages ported before and cached weights")
    ap.add_argument("--rebuild", action="store_true", help="port again even when this commit was ported before")
    ap.add_argument("--timeout", type=int, default=600, help="seconds to wait for loom-serve to load the model")
    known = ap.parse_args(kept)
    spec = known.spec or known.hf
    if not spec or (known.spec and known.hf):
        ap.error("give the model once: loom-next serve ORG/REPO[:QUANT] (or -hf ORG/REPO[:QUANT])")
    return known, spec, ignored, extra


def _interrupt(*_):
    raise KeyboardInterrupt


def serve(argv):
    a, spec, ignored, extra = parse(argv)
    signal.signal(signal.SIGTERM, _interrupt)   # loom-serve runs in its own session: stop it with us
    if a.hf_token:
        os.environ["HF_TOKEN"] = a.hf_token
    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        repo, quant = parse_spec(spec)
        quant = quant or (drafters.lookup(repo) or {}).get("quant") or "Q4_K_M"
        if ignored:
            print(f"(ignored, no Loom meaning: {', '.join(ignored)})")
        step(1, f"Porting {repo} ({quant})")
        work = port_package(repo, quant, a.revision, a.offline, a.rebuild)
        gpu, qs, exe = preflight(work, a)
        step(2, "Weights")
        fetch_weights(work, a.offline)
        step(3, "Starting loom-serve")
        sys.exit(launch(work, a, extra, gpu, qs, exe))
    except Stop as ex:
        print(f"\n{ex}", flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
        sys.exit(130)
