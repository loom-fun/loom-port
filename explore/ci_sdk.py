"""Find an hrx-loom Windows CI wheel that both opens this GPU and still runs 0.1.0-format packages (the loom-fun hub's).

  python ci_sdk.py list                 main-branch artifacts (oldest first) -> ci_artifacts.json
  python ci_sdk.py probe ARTIFACT_ID    install into ~/loom/ci-<id>, serve PKG, print: too_old | too_new | ready | other
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/loom")
PKGS = [os.path.join(HERE, "..", "hub", "bartowski-Qwen2.5-0.5B-Instruct-loom", "model.json"),
        os.path.join(HERE, "new_out", "bartowski-Qwen2.5-3B-Instruct-GGUF-loom", "pkg", "model.json")]


def gh(path):
    p = subprocess.run(["gh", "api", path], capture_output=True, text=True, encoding="utf-8")
    return json.loads(p.stdout) if p.returncode == 0 else {}


def list_artifacts():
    out = []
    for page in range(1, 30):
        a = gh(f"repos/ROCm/hrx-system/actions/artifacts?per_page=100&page={page}&name=loom-sdk-wheel-windows-Release").get("artifacts", [])
        if not a:
            break
        out += [x for x in a if not x["expired"] and x["workflow_run"]["head_branch"] in ("main", "v0.1.0", "v0.2.0")]
    out.sort(key=lambda x: x["created_at"])
    rows = [{"id": x["id"], "t": x["created_at"], "b": x["workflow_run"]["head_branch"], "sha": x["workflow_run"]["head_sha"]} for x in out]
    json.dump(rows, open(os.path.join(HERE, "ci_artifacts.json"), "w"), indent=0)
    print(f"{len(rows)} artifacts, {rows[0]['t']} .. {rows[-1]['t']}" if rows else "none")
    for r in rows:
        if r["b"] != "main":
            print("  tag", r["b"], r["t"], r["id"])


def install(art):
    d = os.path.join(ROOT, f"ci-{art}")
    py = os.path.join(d, ".venv", "Scripts", "python.exe")
    if os.path.exists(os.path.join(d, ".venv", "Scripts", "loom-serve.exe")):
        return d
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, "sdk.zip")
    if not os.path.exists(z):
        with open(z, "wb") as f:
            f.write(subprocess.run(["gh", "api", f"repos/ROCm/hrx-system/actions/artifacts/{art}/zip"], capture_output=True).stdout)
    zipfile.ZipFile(z).extractall(d)
    whl = next(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".whl") and "+" not in f)
    subprocess.run([sys.executable, "-m", "venv", os.path.join(d, ".venv")], check=True)
    subprocess.run([py, "-m", "pip", "install", "-q", whl + "[hf]"], check=True)
    return d


def serve(d, model, port):
    exe = os.path.join(d, ".venv", "Scripts", "loom-serve.exe")
    log = open(os.path.join(d, f"serve_{port}.log"), "w")
    args = [exe, "--device=amdgpu", f"--listen=127.0.0.1:{port}", f"--model={model}", "--workers=8", "--memory_bytes=17179869184"]
    if "hub" in model:
        args.append("--preset=chat")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    verdict, msg = "other", ""
    for _ in range(90):
        time.sleep(2)
        if p.poll() is not None:
            break
        try:
            s = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=5))
            m = s["data"][0]["loom"]
            if m.get("registration") in ("ready", "failed"):
                verdict, msg = ("ready", "") if m["registration"] == "ready" else ("failed", m.get("error", {}).get("message", ""))
                break
        except Exception:  # noqa: BLE001
            pass
    if p.poll() is None:
        p.kill()
    log.close()
    text = open(os.path.join(d, f"serve_{port}.log"), encoding="utf-8", errors="replace").read()
    msg = msg or text.strip()[-300:]
    if "UNIMPLEMENTED" in msg and "libamdf" in msg:
        verdict = "too_old"
    elif "unknown op" in msg or "unknown model field" in msg:
        verdict = "too_new"
    return verdict, msg


def probe(art):
    d = install(art)
    res = []
    for i, model in enumerate(PKGS):
        v, msg = serve(d, model, 8170 + i)
        res.append(v)
        print(f"  {os.path.basename(os.path.dirname(model)) or model}: {v} {msg[:200]}")
        if v != "ready":
            break
    print(f"artifact {art}: {res}")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "list":
        list_artifacts()
    else:
        probe(int(sys.argv[2]))
