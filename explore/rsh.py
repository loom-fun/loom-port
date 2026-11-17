"""Run commands on / copy files to a remote GPU box over SSH: $HALO_HOST, $HALO_USER, password from $HALO_PW (never stored).

  python rsh.py run "CMD"
  python rsh.py put LOCAL REMOTE          (a directory is copied recursively)
"""
import os
import sys

import paramiko

HOST, USER = os.environ["HALO_HOST"], os.environ["HALO_USER"]


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=os.environ["HALO_PW"], timeout=20)
    return c


def run(cmd):
    c = client()
    _, out, err = c.exec_command(cmd, get_pty=True)
    for line in iter(out.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = out.channel.recv_exit_status()
    c.close()
    return rc


def put(local, remote):
    c = client()
    s = c.open_sftp()

    def mkdirs(p):
        parts = p.split("/")
        for i in range(2, len(parts) + 1):
            d = "/".join(parts[:i])
            try:
                s.stat(d)
            except IOError:
                s.mkdir(d)

    if os.path.isdir(local):
        for root, _, files in os.walk(local):
            rel = os.path.relpath(root, local).replace("\\", "/")
            rdir = remote if rel == "." else f"{remote}/{rel}"
            mkdirs(rdir)
            for f in files:
                s.put(os.path.join(root, f), f"{rdir}/{f}")
    else:
        mkdirs(remote.rsplit("/", 1)[0])
        s.put(local, remote)
    s.close()
    c.close()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        sys.exit(run(sys.argv[2]))
    if sys.argv[1] == "sh":
        name = os.path.basename(sys.argv[2])
        put(sys.argv[2], f"/home/{USER}/loom-next-test/scripts/{name}")
        sys.exit(run(f"bash ~/loom-next-test/scripts/{name} " + " ".join(sys.argv[3:])))
    put(sys.argv[2], sys.argv[3])
