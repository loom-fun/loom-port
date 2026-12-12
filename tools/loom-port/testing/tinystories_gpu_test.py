#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Compare packaged AMD GPU execution with llama.cpp's CPU greedy token IDs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PROMPT = "Once upon a time"
TOKEN_COUNT = 32
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] + ': ' + message['content'] + '</s>' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
)


def request(base, path, body=None, timeout=300):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    query = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with opener.open(query, timeout=timeout) as response:
            data = response.read(2 * 1024 * 1024 + 1)
            if len(data) > 2 * 1024 * 1024:
                raise RuntimeError("Serve response exceeds the local check limit")
            return json.loads(data)
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"HTTP {error.code}: {error.read(4000).decode(errors='replace')}"
        ) from error


def stop(process, process_group=True):
    if process.poll() is not None:
        return
    for sig, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            if process_group:
                os.killpg(process.pid, sig)
            else:
                process.send_signal(sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
            if sig != signal.SIGINT:
                raise RuntimeError(
                    f"Owned process {process.pid} required forced shutdown"
                )
            return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError(f"Could not stop owned process {process.pid}")


def reference(gguf, server, directory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    log = directory / "llama-server.log"
    with log.open("w") as stream:
        process = subprocess.Popen(
            [
                server,
                "--model",
                gguf,
                "--device",
                "none",
                "--n-gpu-layers",
                "0",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--ctx-size",
                "128",
                "--threads",
                "4",
                "--parallel",
                "1",
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 20
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {process.returncode}")
                try:
                    request(base, "/health", timeout=1)
                    break
                except (urllib.error.URLError, RuntimeError):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            ids = request(
                base, "/tokenize", {"content": PROMPT, "add_special": True}, timeout=10
            )["tokens"]
            response = request(
                base,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": TOKEN_COUNT,
                    "temperature": 0,
                    "cache_prompt": False,
                    "return_tokens": True,
                    "stream": False,
                },
                timeout=15,
            )
            tokens = response["tokens"]
            text = response["content"]
            if len(tokens) != TOKEN_COUNT or len(text.split()) < 10:
                raise RuntimeError(
                    f"llama.cpp did not produce a full story fragment: {response}"
                )
            return ids, tokens, text
        except Exception:
            print(log.read_text(), file=sys.stderr)
            raise
        finally:
            stop(process)


def package(converter, gguf, tokenizer, directory, platform):
    template = directory / "story.jinja"
    template.write_text(CHAT_TEMPLATE, encoding="utf-8")
    result = directory / "package"
    subprocess.run(
        [
            converter,
            f"--gguf={gguf}",
            f"--tokenizer={tokenizer}",
            f"--chat-template-file={template}",
            f"--platform={platform}",
            "--context-capacity=128",
            "--prefill-capacity=8",
            "--format=bc",
            f"--output-dir={result}",
        ],
        check=True,
        timeout=30,
    )
    manifest = result / "model.json"
    definition = json.loads(manifest.read_text())["definition"]
    if definition["sources"] != ["model.loombc"]:
        raise RuntimeError(
            f"Expected a bytecode package, found {definition['sources']}"
        )
    for name in ("model.loombc", "prepare.loom", "control.loom", "weights.loom"):
        if not (result / name).stat().st_size:
            raise RuntimeError(f"Empty package product: {name}")
    return manifest


def check_memory_limits():
    required = {
        "memory.max": os.environ.get("TINYSTORIES_MEMORY_MAX_BYTES"),
        "memory.swap.max": os.environ.get("TINYSTORIES_MEMORY_SWAP_MAX_BYTES"),
    }
    if not any(required.values()):
        return
    cgroup = next(
        line.removeprefix("0::").lstrip("/")
        for line in Path("/proc/self/cgroup").read_text().splitlines()
        if line.startswith("0::")
    )
    memory = Path("/sys/fs/cgroup") / cgroup
    for name, expected in required.items():
        if expected:
            actual = (memory / name).read_text().strip()
            if actual != expected:
                raise RuntimeError(f"Expected cgroup {name}={expected}, found {actual}")
            print(f"Cgroup {name}={actual}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("converter", type=Path)
    parser.add_argument("runner", type=Path)
    parser.add_argument(
        "--platform", default=os.environ.get("TINYSTORIES_PLATFORM") or "auto"
    )
    args = parser.parse_args()
    gguf = Path(os.environ["TINYSTORIES_GGUF"])
    tokenizer = Path(os.environ["TINYSTORIES_TOKENIZER"])
    server = Path(os.environ["TINYSTORIES_LLAMA_SERVER"])
    check_memory_limits()
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.environ["TEST_TMPDIR"]) as scratch:
        directory = Path(scratch)
        manifest = package(
            args.converter.absolute(), gguf, tokenizer, directory, args.platform
        )
        ids, tokens, story = reference(gguf, server, directory)
        with gguf.open("rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
        print(f"GGUF SHA-256: {digest}", flush=True)
        print(
            f"llama.cpp prompt IDs: {ids}\nllama.cpp greedy IDs: {tokens}", flush=True
        )
        print(f"{PROMPT}{story}", flush=True)
        oracle = directory / "tokens.txt"
        completion_path = directory / "completion.txt"
        oracle.write_text(
            " ".join(map(str, [len(ids), len(tokens), *ids, *tokens])) + "\n"
        )
        native_started = time.monotonic()
        result = subprocess.run(
            [args.runner.absolute()],
            env=dict(
                os.environ,
                TINYSTORIES_PACKAGE=str(manifest),
                TINYSTORIES_TOKEN_ORACLE=str(oracle),
                TINYSTORIES_COMPLETION=str(completion_path),
                LOOM_SERVE_DIR=str(directory / "serve-state"),
            ),
            check=True,
            timeout=40,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(result.stdout, end="")
        completion = completion_path.read_bytes().decode("utf-8")
        if completion != story:
            raise RuntimeError(
                f"Decoded completion differs: {completion!r} vs {story!r}"
            )
        print(f"Loom completion: {completion}")
        print(
            f"Native load, generation and reset replay: {time.monotonic() - native_started:.2f}s"
        )
    print(f"TinyStories smoke: {time.monotonic() - started:.2f}s")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        if error.stdout:
            print(error.stdout, end="", file=sys.stderr)
        raise
