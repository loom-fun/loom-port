"""Prototype of the tool's first screen: what the published loom-fun packages already cover for a GGUF, and whether
an LLM is needed at all. Header-only (HTTP range reads for a hub GGUF), CPU, ~30 s, no LLM.

  python triage.py SLUG                    a published package, judged leave-one-out against the other 50
  python triage.py ORG/REPO[:FILE.gguf]    any GGUF on the hub

Stages (each one is a strategy measured in exp1..exp6):
  1 kernels : header requirement units vs every published package (exp3)    -> "N % of kernels already published"
  2 config  : the kit's inspect_gguf.py + review rules learned from the 51 published llm_config.json (exp6)
  3 flags   : header keys the corpus's reviewers never saw next to a rule, or that always needed a reviewed key
  4 verdict : no new op and no flag -> build with the kit, no LLM; else the exact list of what the LLM must do
"""
import collections
import json
import os
import subprocess
import sys
import tempfile
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp3_signatures as e3  # noqa: E402
import exp6_review as e6  # noqa: E402
from exp4_generator import kit_dir  # noqa: E402
from stub import write_stub_sparse  # noqa: E402

FLEET = e6.FLEET


def kit_for(arch, manifest, rows):
    kits = collections.Counter(manifest[s].get("kit") for s, (a, _, _) in rows.items() if a == arch)
    return kits.most_common(1)[0][0] if kits else None


def run_inspect(dumps, gguf_name, kit):
    work = tempfile.mkdtemp(prefix="triage-")
    try:
        for name, d in dumps.items():
            write_stub_sparse(d, os.path.join(work, name))
        k = kit_dir(kit, work)
        p = subprocess.run([sys.executable, os.path.join(k, "inspect_gguf.py"), gguf_name, "fresh.json"], cwd=work,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            return None, (p.stdout + p.stderr).strip().splitlines()[-1:]
        out = p.stdout.splitlines()
        return json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8")), \
            [ln for ln in out if ln.startswith("chat FAIL") or ln.startswith("WARNING")]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(spec):
    manifest = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
    rows = {s: tuple(v) for s, v in json.load(open(os.path.join(HERE, "exp6_inspect.json"), encoding="utf-8")).items()}
    F = e3.fleet()
    if spec in manifest:
        exclude, m = spec, manifest[spec]
        dumps = {n: e3.gguf_stub.load(os.path.join(FLEET, f["dump"])) for n, f in m["files"].items()}
        main_name = os.path.basename(json.load(open(os.path.join(FLEET, spec, "llm_config.json"), encoding="utf-8"))["gguf"])
        hkeys = e6.header_keys(spec)
    else:
        from huggingface_hub import HfApi
        exclude = None
        repo, _, fn = spec.partition(":")
        if not fn:
            files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".gguf") and "mmproj" not in f.lower()]
            fn = next((f for f in files if "Q4_K_M" in f and ("-of-" not in f or "00001-of" in f)), files[0])
        main_name = os.path.basename(fn)
        dumps = {main_name: e3.gguf_stub.dump(f"https://huggingface.co/{repo}/resolve/main/{fn}")}
        d = dumps[main_name]
        hkeys = frozenset(e["key"].split(".", 1)[1] for e in d["kv"] if "." in e["key"]
                          and not e["key"].startswith(("general.", "tokenizer.", "quantize.", "imatrix.")))
    arch, U = e3.units(dumps[main_name])
    corpus = [e3.closure(V) for s, (_, V) in F.items() if s != exclude]
    s = e3.score(U, corpus)
    archs = {a for s2, (a, _) in F.items() if s2 != exclude}

    print(f"== {spec}  (arch {arch}{'' if arch in archs else ', NEVER PORTED'})")
    print(f"kernels : {100 * s['have']:.0f}% already published, {100 * s['regen']:.0f}% re-specialized by the kit, "
          f"{100 * s['new']:.0f}% new")
    for u in s["new_units"][:12]:
        print(f"           new  {u}")

    rest = {k: v for k, v in rows.items() if k != exclude}
    kit = manifest[spec].get("kit") if spec in manifest else kit_for(arch, manifest, rest)
    fresh, warn = run_inspect(dumps, main_name, kit)
    if fresh is None:
        print(f"config  : inspect_gguf.py FAILED with kit {kit or 'starter'}: {warn}")
        print("verdict : LLM port (the kit cannot read this model)")
        return
    rules = e6.learn(rows, exclude=exclude)
    chat_before = json.dumps(fresh.get("chat"), sort_keys=True)
    cfg, flags = e6.apply_rules(fresh, rules, hkeys, e6.implied(rows, exclude=exclude), e6.learn_chat(rows, exclude=exclude))
    if json.dumps(cfg.get("chat"), sort_keys=True) != chat_before:
        print("chat    : derived block matches reviewed packages whose review changed it -> their reviewed block taken")
    applied = sorted(k for (a, k), _ in rules.items() if a == arch and k not in {f for f, _ in flags})
    print(f"config  : kit {kit or 'starter'} inspect_gguf.py + {len(applied)} learned review rule(s) {applied}")
    bad_chat = not cfg.get("chat") or any(w.startswith("chat FAIL") or "chat" in w for w in warn)
    print(f"chat    : {'NEEDS REVIEW' if bad_chat else 'derived from the template, every probe OK or unsupported by it'}")
    for w in warn:
        print(f"kit     : {w[:150]}")
    for k, why in flags:
        print(f"flag    : '{k}' - the reviewed corpus never decided it with header key(s) {why}")

    todo = [f"port op {u}" for u in s["new_units"]] + [f"review '{k}'" for k, _ in flags] + (["review chat"] if bad_chat else []) \
        + [f"kit warning: {w[9:70]}" for w in warn if "chat" not in w and not w.startswith("chat")]
    if not todo:
        print("verdict : NO LLM - build with the kit, then the golden/e2e check (all kernels have published twins)")
    else:
        print(f"verdict : LLM needed for {len(todo)} item(s): " + "; ".join(todo[:10]))
    if exclude:
        v = json.load(open(os.path.join(HERE, "exp6.json")))["verdict"].get(exclude, {})
        print(f"truth   : published config differs from this prediction in {v.get('diff') or 'nothing'}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
        print()
