"""loom-next: port GGUF models to Loom by reusing what the loom-fun hub already published, with no LLM when possible.

  python -m loom_next triage SPEC...           what is already done, and whether an LLM is needed (header only, seconds)
  python -m loom_next port ORG/REPO [options]  build the package with the learned review (no LLM)
  python -m loom_next evaluate [--slugs A,B]   leave-one-out over the published models: the 46/52 measurement
  python -m loom_next corpus                   re-harvest corpus/reviews.json from the published models' headers

SPEC is a published package slug (judged leave-one-out against the other models) or ORG/REPO[:FILE.gguf] on Hugging Face.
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
    sub.add_parser("corpus")
    a = ap.parse_args()
    if a.cmd == "triage":
        from .triage import triage
        for spec in a.spec:
            triage(spec)
            print()
    elif a.cmd == "port":
        from .port import port
        port(a)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate
        evaluate(a)
    else:
        from .review import build_corpus
        print(f"{len(build_corpus())} published models harvested into corpus/reviews.json")
