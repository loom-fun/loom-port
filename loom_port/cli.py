"""loom-port: port GGUF models to Loom with the package generator alone, and stop where it can't be trusted.

  loom-port ORG/REPO [options]       build the package (no LLM); stops when the generator can't be trusted
                                     (the same as `loom-port port ORG/REPO`); ends with the command that serves it
  loom-port triage SPEC...           what is already done, and whether an LLM is needed (header only, seconds)
  loom-port evaluate [--slugs A,B] [--use INPUTS]
                                     rebuild the validated models as port would, and compare
  loom-port record WORK --kernel-tests LOG --gates LOG
                                     add a port validated on hardware (real weights) to loom_port/support.json
  loom-port support [--refresh [--packages DIR]]
                                     what the generator is trusted to build (the validated models)
  loom-port drafters [--import-corpus]
                                     the drafter each model decodes with (measured on hardware)
  loom-port regress run MODELS.json --out DIR | regress compare BASE NEW
                                     port a model list (tests/models300.json) and compare package by package

SPEC is ORG/REPO[:FILE.gguf] on Hugging Face, or a validated model's slug of support.json (judged as if it were new).
`python -m loom_port` is the same command, from a clone without installing.
"""
import argparse
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="loom-port", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("triage")
    t.add_argument("spec", nargs="+")
    p = sub.add_parser("port")
    p.add_argument("repo")
    p.add_argument("--quant", default=None, help="the GGUF quant (default Q4_K_M, or the one drafters.json measured the repo with)")
    p.add_argument("--revision", default="main", help="the GGUF repo's revision (a commit pins the exact files)")
    p.add_argument("--out", default=None, help="output directory (default out/<repo>-loom)")
    p.add_argument("--tokenizer", default=None, help="full HF tokenizer.json (default: generated from the GGUF, checked against the base model's)")
    p.add_argument("--weights", default=None, help="the real GGUF: placed in pkg/parameter/ instead of the header stub")
    p.add_argument("--gpu", default=None, help="the GPU the printed serve command is for (default strix-halo), e.g. radeon-r9700")
    p.add_argument("--unvalidated", action="store_true",
                   help="build despite the stops, to validate the package on hardware (then `record` it); not trusted")
    r = sub.add_parser("record")
    r.add_argument("work", help="a `port` output built with --weights")
    r.add_argument("--kernel-tests", required=True, help="run_kernel_tests.sh output: must end N/N passed")
    r.add_argument("--gates", required=True, help="loom-benchmark gates.sh output: must say GATES PASS")
    r.add_argument("--device", default="gfx1151", help="the GPU the evidence comes from")
    r.add_argument("--slug", default=None, help="the support.json entry (default <repo>-loom; another one keeps a recorded "
                                                "model of the same repo, e.g. one of its earlier GGUF layouts)")
    e = sub.add_parser("evaluate")
    e.add_argument("--slugs", default="")
    e.add_argument("--use", default="", help="validated inputs to give back, comma-separated: build, drafter, vision, "
                                             "tuning, model_id, tokenizer, or all (default: none, exactly what port builds)")
    e.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    e.add_argument("--out", default="evaluate_out")
    s = sub.add_parser("support")
    s.add_argument("--refresh", action="store_true",
                   help="recompute every model's units from corpus/headers/ and the loom-fun expected packages from "
                        "huggingface.co/loom-fun")
    s.add_argument("--packages", default=None,
                   help="with --refresh: read the loom-fun packages from DIR/<slug>/ instead of downloading them")
    d = sub.add_parser("drafters")
    d.add_argument("--import-corpus", action="store_true",
                   help="re-read the drafters of the loom-fun packages of corpus/ into loom_port/drafters.json")
    g = sub.add_parser("regress")
    gs = g.add_subparsers(dest="regress_cmd", required=True)
    gr = gs.add_parser("run")
    gr.add_argument("models", help="a model list, e.g. tests/models300.json")
    gr.add_argument("--out", required=True)
    gr.add_argument("--ranks", default="", help="only these ranks of the list, comma-separated")
    gr.add_argument("--jobs", type=int, default=10)
    gr.add_argument("--timeout", type=int, default=900)
    gc = gs.add_parser("compare")
    gc.add_argument("base")
    gc.add_argument("new")
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] not in sub.choices and argv[0] not in ("-h", "--help"):
        argv = ["port"] + argv
    a = ap.parse_args(argv)
    if a.cmd == "regress":
        from .regress import main as regress_main
        regress_main(a)
    elif a.cmd == "triage":
        from .triage import triage
        for spec in a.spec:
            triage(spec)
            print()
    elif a.cmd == "port":
        from .port import port
        port(a)
    elif a.cmd == "record":
        from .record import record
        record(a)
    elif a.cmd == "support":
        from .support import main as support_main
        support_main(a)
    elif a.cmd == "drafters":
        from .drafters import main as drafters_main
        drafters_main(a)
    else:
        from .evaluate import evaluate
        evaluate(a)
