"""Write docs/assets/report-data.js from the artifacts of .github/workflows/report.yml.

The report page reads every number from that one generated file, so no number on it is typed by hand. A section whose
job failed (or didn't run) keeps its previous value and its previous run, so the page shows how old it is.

    python docs/build_data.py --artifacts DIR --run-url URL --commit SHA [--results reference=success,...]

DIR holds the downloaded artifacts: report-reference-all/ (evaluate_all.json, support.json), report-reference-port/
(evaluate_port.json), report-coverage/ (coverage.json, machine.txt) and report-hub/ (hub.json).

The Hugging Face avatar of each loom-draft card's GGUF uploader is downloaded here too, into docs/assets/avatars/, so
the page never loads anything from Hugging Face (some corporate proxies block it). An org whose file is already there
is neither looked up nor downloaded again; delete the file to refresh it.
"""
import argparse
import datetime
import glob
import json
import os
import statistics
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets", "report-data.js")
AVATARS = os.path.join(HERE, "assets", "avatars")
PREFIX = "window.REPORT_DATA = "
EXT = {"image/webp": "webp", "image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/svg+xml": "svg"}


def previous(path):
    try:
        text = open(path, encoding="utf-8").read()
        return json.loads(text[text.index(PREFIX) + len(PREFIX):].rstrip().rstrip(";"))
    except (OSError, ValueError):
        return {}


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def evaluate_summary(results, support):
    """The counts evaluate prints at the end of a run (loom_port/evaluate.py)."""
    src = {s: (support.get(s) or {}).get("source") for s in results}
    same = [s for s, r in results.items() if r.get("identical")]
    secs = sorted(r["seconds"] for r in results.values() if r.get("seconds") is not None)
    by_source = {k: {"identical": sum(src[s] == k for s in same), "of": sum(v == k for v in src.values())}
                 for k in sorted(set(src.values()) - {None})}
    return {"models": len(results), "identical": len(same), "by_source": by_source,
            "presets_identical": sum("presets" in r and not r["presets"] for r in results.values()),
            "stops": sum(bool(r.get("stops")) for r in results.values()),
            "unexplained": sorted(s for s, r in results.items()
                                  if not r.get("identical") and not r.get("stops") and not r.get("inputs")),
            "seconds_median": statistics.median(secs) if secs else None,
            "not_identical": sorted(s for s in results if s not in same)}


def reference(d):
    a, p = load(os.path.join(f"{d}-all", "evaluate_all.json")), load(os.path.join(f"{d}-port", "evaluate_port.json"))
    sup = load(os.path.join(f"{d}-all", "support.json"))
    if a is None or p is None or sup is None:
        return None
    sup = sup["models"]
    return {"all": evaluate_summary(a, sup), "port": evaluate_summary(p, sup)}


def coverage(d, partial):
    c = load(os.path.join(d, "coverage.json"))
    if c is None:
        return None
    s = c["summary"]
    machine = open(os.path.join(d, "machine.txt")).read().strip() if os.path.exists(os.path.join(d, "machine.txt")) else None
    not_ported = [{k: r.get(k) for k in ("rank", "model", "repo", "arch", "reason", "detail")}
                  for r in c["models"] if not r["ported"]]
    return s | {"partial": partial, "machine": machine, "not_ported_models": not_ported}


def avatar(name):
    """Avatar URL for a Hugging Face org or user, or None if neither lookup answers."""
    for kind in ("organizations", "users"):
        url = f"https://huggingface.co/api/{kind}/{urllib.parse.quote(name)}/avatar"
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                found = json.load(r).get("avatarUrl")
        except (OSError, ValueError):
            continue
        if found:
            return found
    return None


def avatar_file(org):
    """Path of ORG's avatar relative to docs/, downloading it on first use; None if Hugging Face has none."""
    have = glob.glob(os.path.join(AVATARS, f"{glob.escape(org)}.*"))
    if not have:
        url = avatar(org)
        if not url:
            return None
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                ext, body = EXT.get(r.headers.get_content_type()), r.read()
        except (OSError, ValueError):
            return None
        if not ext:
            return None
        os.makedirs(AVATARS, exist_ok=True)
        have = [os.path.join(AVATARS, f"{org}.{ext}")]
        with open(have[0], "wb") as f:
            f.write(body)
    return os.path.relpath(have[0], HERE).replace(os.sep, "/")


def card_orgs(hub):
    """The GGUF uploader of every loom-draft card in HUB. A card is named <uploader>-<model>-loom with the uploader's
    "/" flattened, so it is matched against the longest known uploader (lmstudio-community before lmstudio)."""
    known = {m["q4_repo"].split("/")[0] for m in (load(os.path.join(HERE, "..", "loom_port", "targets.json")) or {}).get("models", [])}
    for m in ((load(os.path.join(HERE, "..", "loom_port", "support.json")) or {}).get("models") or {}).values():
        known |= {f["repo"].split("/")[0] for f in (m.get("files") or {}).values() if f.get("repo")}
    known = sorted(known, key=len, reverse=True)
    names = [c["repo"].split("/", 1)[1] for c in hub["target"]["cards"]] + [p["model"] for p in hub["reference"]["pairs"]]
    return {o for o in (next((o for o in known if n.startswith(f"{o}-")), None) for n in names) if o}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--run-url", default=None)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--results", default="", help="job=result,... (needs.<job>.result)")
    ap.add_argument("--partial-coverage", action="store_true", help="coverage ran on part of the target set only")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    results = dict(kv.split("=", 1) for kv in a.results.split(",") if "=" in kv)
    old = previous(a.out)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    fresh = {
        "reference": reference(os.path.join(a.artifacts, "report-reference")),
        "coverage": coverage(os.path.join(a.artifacts, "report-coverage"), a.partial_coverage),
        "hub": load(os.path.join(a.artifacts, "report-hub", "hub.json")),
    }
    data = {"generated": now, "run": a.run_url, "commit": a.commit}
    for k, v in fresh.items():
        if v is not None and results.get(k, "success") == "success":
            data[k] = {"date": now, "run": a.run_url, "commit": a.commit, "data": v}
        elif k in old:
            data[k] = old[k] | {"stale": True, "last_result": results.get(k, "missing")}
        else:
            data[k] = None
    if data.get("hub"):
        data["avatars"] = {o: avatar_file(o) for o in sorted(card_orgs(data["hub"]["data"]), key=str.lower)}
        print(f"avatars: {len(data['avatars'])} orgs, {sum(v is None for v in data['avatars'].values())} without one")
    targets = load(os.path.join(HERE, "..", "loom_port", "targets.json"))
    if targets:
        data["targets"] = {"models": len(targets["models"]), "generated": targets["generated"],
                           "summary": targets["selection"]["summary"]}

    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Generated by docs/build_data.py from the artifacts of .github/workflows/report.yml. Do not edit.\n")
        f.write(PREFIX)
        json.dump(data, f, indent=1)
        f.write(";\n")
    print(f"{a.out}: " + ", ".join(f"{k} {'new' if data.get(k) and not data[k].get('stale') else 'kept' if data.get(k) else 'none'}"
                                   for k in fresh))


if __name__ == "__main__":
    main()
