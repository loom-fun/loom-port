"""loom-next: port GGUF models to Loom with the package generator, checked against what the loom-fun hub already published.

  python -m loom_next triage SPEC...           what is already done, and whether an LLM is needed (header only, seconds)
  python -m loom_next port ORG/REPO [options]  build the package (no LLM); stops when the generator can't be trusted
  python -m loom_next evaluate [--slugs A,B]   rebuild the published models from their headers and compare

SPEC is a published package slug (judged as if it were new) or ORG/REPO[:FILE.gguf] on Hugging Face.
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser(prog="python -m loom_next", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("triage")
    t.add_argument("spec", nargs="+")
    p = sub.add_parser("port")
    p.add_argument("repo")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--out", default=None, help="output directory (default out/<repo>-loom)")
    p.add_argument("--tokenizer", default=None, help="full HF tokenizer.json (default: found from the GGUF's base model)")
    p.add_argument("--weights", default=None, help="the real GGUF: placed in pkg/parameter/ instead of the header stub")
    e = sub.add_parser("evaluate")
    e.add_argument("--slugs", default="")
    e.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    e.add_argument("--out", default="evaluate_out")
    a = ap.parse_args()
    if a.cmd == "triage":
        from .triage import triage
        for spec in a.spec:
            triage(spec)
            print()
    elif a.cmd == "port":
        from .port import port
        port(a)
    else:
        from .evaluate import evaluate
        evaluate(a)
