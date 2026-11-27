#!/usr/bin/env python3
"""The GitHub side of .github/workflows/build-issue.yml: Claude Code turns an issue labeled clearance-to-build into a PR.

  build_issue.py deadline [--minutes 230]       epoch seconds of the agent's hard stop: the run's start + minutes
  build_issue.py prompt --issue N --branch B --deadline T --work DIR -o FILE
                                                .github/claude/build-issue.md filled with the issue and its comments
  build_issue.py follow                         reads Claude Code's stream-json on stdin, prints its text and tool calls
  build_issue.py publish --issue N --branch B --base SHA --base-ref main --work DIR --exit CODE
      the branch has commits: push it and open a PR (ready when DIR/status says complete and Claude exited 0, else a
      draft), then comment on the issue; no commits: comment with DIR/pr.md (why it was declined or what failed), and
      close the issue as not planned when DIR/status says declined (a closed issue keeps trending_issues.py from
      opening the model again).
      Removes the label either way, so adding it again starts a new run.
  build_issue.py comment --issue N TEXT

GH_TOKEN pushes and calls the API; GITHUB_REPOSITORY, GITHUB_RUN_ID and GITHUB_SERVER_URL come from Actions.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LABEL = "clearance-to-build"
REPO = os.environ.get("GITHUB_REPOSITORY", "loom-fun/loom-next")
RUN_URL = f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/{REPO}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"


def api(path, method="GET", data=None):
    req = urllib.request.Request(f"https://api.github.com/{path}", method=method,
                                 data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                                          "Accept": "application/vnd.github+json", "User-Agent": "loom-next-build-issue"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
        return json.loads(body) if body else None


def comment(issue, text):
    api(f"repos/{REPO}/issues/{issue}/comments", "POST", {"body": text})


def cmd_deadline(a):
    try:
        start = dt.datetime.fromisoformat(api(f"repos/{REPO}/actions/runs/{os.environ['GITHUB_RUN_ID']}")["run_started_at"]
                                          .replace("Z", "+00:00")).timestamp()
    except Exception as ex:  # noqa: BLE001  no API: count from now
        print(f"run start unknown ({type(ex).__name__}: {ex}), counting from now", file=sys.stderr)
        start = dt.datetime.now(dt.timezone.utc).timestamp()
    print(int(start + a.minutes * 60))


def cmd_prompt(a):
    issue = api(f"repos/{REPO}/issues/{a.issue}")
    comments = api(f"repos/{REPO}/issues/{a.issue}/comments?per_page=100")
    notes = [f"**@{c['user']['login']}** ({c['created_at'][:10]}):\n\n{c['body']}" for c in comments
             if c["user"]["type"] != "Bot"]
    deadline = dt.datetime.fromtimestamp(a.deadline, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    text = open(os.path.join(ROOT, ".github", "claude", "build-issue.md"), encoding="utf-8").read()
    for k, v in {"ISSUE": str(a.issue), "TITLE": issue["title"], "BODY": issue.get("body") or "(no description)",
                 "COMMENTS": "## Comments\n\n" + "\n\n".join(notes) if notes else "", "DEADLINE": deadline,
                 "BRANCH": a.branch, "WORK": a.work, "LOOM_SKILLS": os.environ.get("LOOM_SKILLS", "")}.items():
        text = text.replace("{{" + k + "}}", v)
    open(a.o, "w", encoding="utf-8").write(text)
    print(f"issue #{a.issue}: {issue['title']} (deadline {deadline})")


def cmd_follow(_):
    for line in sys.stdin:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "assistant":
            for c in ev["message"].get("content", []):
                if c.get("type") == "text" and c["text"].strip():
                    print(c["text"].strip(), flush=True)
                elif c.get("type") == "tool_use":
                    arg = c["input"].get("command") or c["input"].get("file_path") or c["input"].get("pattern") or ""
                    print(f"  [{c['name']}] {str(arg).splitlines()[0][:200] if arg else ''}", flush=True)
        elif ev.get("type") == "result":
            print(f"== {ev.get('subtype')}: {ev.get('num_turns')} turns, {round(ev.get('duration_ms', 0) / 60000)} min, "
                  f"${ev.get('total_cost_usd', 0):.2f}", flush=True)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def read(path, default=""):
    try:
        return open(path, encoding="utf-8").read().strip()
    except OSError:
        return default


def cmd_publish(a):
    status = (read(os.path.join(a.work, "status")).split() or ["none"])[0].lower()
    pr = read(os.path.join(a.work, "pr.md"))
    title, _, body = pr.partition("\n")
    title = title.lstrip("# ").strip() or f"Support for #{a.issue}"
    body = body.strip() or "(Claude Code wrote no description.)"
    timed_out = a.exit in (124, 137)
    commits = int(git("rev-list", "--count", f"{a.base}..HEAD"))
    why = ("it ran out of time" if timed_out else f"Claude Code exited with {a.exit}" if a.exit else
           f"its status is `{status}`")
    try:
        if commits:
            ready = status == "complete" and a.exit == 0
            git("push", f"https://x-access-token:{os.environ['GH_TOKEN']}@github.com/{REPO}.git", f"HEAD:refs/heads/{a.branch}")
            footer = (f"\n\n---\n{'Closes' if ready else 'Part of'} #{a.issue}. Built by Claude Code on DevLab "
                      f"([run]({RUN_URL})){'' if ready else f'; a draft because {why}'}.")
            p = api(f"repos/{REPO}/pulls", "POST", {"title": title, "head": a.branch, "base": a.base_ref,
                                                   "body": body + footer, "draft": not ready})
            comment(a.issue, f"{'Opened' if ready else 'Opened a draft'}: {p['html_url']} ({commits} commits"
                             f"{'' if ready else f'; {why}'}).")
            print(p["html_url"])
        else:
            declined = status == "declined" and a.exit == 0
            comment(a.issue, f"No PR: Claude Code committed nothing ({why}, [run]({RUN_URL}))."
                             + (" Closing as not planned." if declined else "") + "\n\n"
                             + (f"**{title}**\n\n{body}" if pr else ""))
            if declined:
                api(f"repos/{REPO}/issues/{a.issue}", "PATCH", {"state": "closed", "state_reason": "not_planned"})
            print(f"no commits ({why}){'; closed the issue' if declined else ''}")
    finally:
        try:
            api(f"repos/{REPO}/issues/{a.issue}/labels/{urllib.parse.quote(LABEL)}", "DELETE")
        except urllib.error.HTTPError as ex:
            if ex.code != 404:
                raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deadline")
    d.add_argument("--minutes", type=int, default=230)
    p = sub.add_parser("prompt")
    for k in ("--issue", "--deadline"):
        p.add_argument(k, type=int, required=True)
    for k in ("--branch", "--work", "-o"):
        p.add_argument(k, required=True)
    sub.add_parser("follow")
    u = sub.add_parser("publish")
    u.add_argument("--issue", type=int, required=True)
    u.add_argument("--exit", type=int, required=True)
    for k in ("--branch", "--base", "--base-ref", "--work"):
        u.add_argument(k, required=True)
    c = sub.add_parser("comment")
    c.add_argument("--issue", type=int, required=True)
    c.add_argument("text")
    a = ap.parse_args()
    if a.cmd == "comment":
        return comment(a.issue, a.text)
    {"deadline": cmd_deadline, "prompt": cmd_prompt, "follow": cmd_follow, "publish": cmd_publish}[a.cmd](a)


if __name__ == "__main__":
    main()
