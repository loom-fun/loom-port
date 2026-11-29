"""Builds a loom-serve package for a dense GGUF LLM from its LLM_CONFIG json.

usage: python build.py CONFIG.json PACKAGE_DIR --tokenizer TOKENIZER.json
           [--context N] [--pool N] [--memory-gib auto] [--prefill 1024] [--rows 4] [--max-tokens 4096] [--model-id ID]

--context defaults to the model's native context (cfg context_length, up to the kernels' 262144) and
--pool (KV positions shared by all rows) to context + max(64k, context/4), both reduced to fit --memory-gib.

Writes PACKAGE_DIR/{model.json, weights.loom, tokenizer.json, program/*.loom,
parameter/<gguf> (symlink)}. Serve it with
  loom-serve --model=PACKAGE_DIR/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=... --listen=...
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.join(HERE, "draft"), os.path.join(HERE, "vision")]
ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("package")
ap.add_argument("--tokenizer", required=True, help="HF tokenizer.json of the same model (download from the base repo)")
ap.add_argument("--context", type=int, default=None, help="max tokens per sequence (default: the model's native context)")
ap.add_argument("--pool", type=int, default=None, help="KV positions shared by all rows and the prefix cache (default: context + max(64k, context/4): one full-context request plus headroom for other rows' history)")
ap.add_argument("--memory-gib", default="auto",
                help="device memory budget for weights + KV pool + workspace. auto (default): enough for a KV pool of "
                     "the default pool, capped at 60%% of physical RAM (GPU memory is system RAM on Strix Halo; the "
                     "benchmarks load one model at a time); 56 when RAM can't be read")
ap.add_argument("--prefill", type=int, default=None,
                help="prefill chunk (prefill_capacity), 1024-4096; default cfg['prefill_capacity'], else 4096 for MoE "
                     "(fuller expert tiles: Flint 2k/8k/32k +22/+38/+28 %% vs 1024), else 2048 for Gemma4 shared-KV, else 1024")
ap.add_argument("--prefill-r9700", type=int, default=None, metavar="N",
                help="prefill chunk of a second preset, `<preset>-r9700`: execution identical except prefill_capacity N (default: "
                     "cfg['prefill_capacity_r9700'], else none). The R9700 (gfx12, 64 CUs) fills its GEMM tiles at larger epochs than "
                     "Strix Halo: Qwen3-0.6B 4096 vs 1024 prefill +7/+13/+18/+20/+24 %% at 1k/2k/8k/16k/32k, Gemma-4-E2B +15/+8/+6/+5/+5, "
                     "Qwen3-1.7B -2/+1/+11/+12/+18, but Qwen3-14B -8/-5/+1/+2/+6 (hidden size <= 2048 benefits). The first preset stays "
                     "the default (Strix Halo); the card's R9700 Quick start fetches `--preset=<preset>-r9700`. Same programs: only "
                     "model.json differs")
ap.add_argument("--slug", default=None, metavar="SLUG",
                help="the package's slug (the name of its repo): matched by the choices' model nodes, loom_next/choices/model/<slug> "
                     "(default: cfg['slug']; without one only a node matching model_id applies)")
ap.add_argument("--prefill-device", action="append", default=[], metavar="DEVICE=N",
                help="--prefill-r9700 for any registry device (repeat): a preset `<preset><device preset suffix>` with prefill_capacity N "
                     "(default: cfg['prefill_capacity_device'] {device: N}); --prefill-r9700 N is --prefill-device radeon-r9700=N")
ap.add_argument("--rows", type=int, default=4, help="initial resident rows (grows on demand); c4 benchmarks need >= 4")
ap.add_argument("--max-tokens", type=int, default=4096, help="default completion length when a request sets none")
ap.add_argument("--temperature", type=float, default=0.0, help="default sampling temperature when a request sets none (0 = greedy)")
ap.add_argument("--top-p", type=float, default=1.0, help="default top_p when a request sets none")
ap.add_argument("--top-k", type=int, default=0, help="default top_k when a request sets none (0 = up to 64 candidates)")
ap.add_argument("--drafter", default=os.environ.get("DRAFTER"), help="DFlash/DFlash2 drafter GGUF (arch dflash) for --draft dflash/auto")
ap.add_argument("--draft", default=os.environ.get("DRAFT", "auto"), choices=["auto", "mtp", "dflash", "ngram", "assist", "none"],
                help="speculative decoding drafter. auto (default): the tuned choice (cfg drafter.kind), else the GGUF's MTP/NextN "
                     "block, else a DFlash drafter, else a Gemma-4 assistant; assist: Gemma-4 assistant GGUF (cfg assistant); ngram: prompt lookup in the row's own history (any model, no drafter "
                     "weights); none: ordinary decoding (also SPEC=off)")
ap.add_argument("--draft-depth", type=int, default=int(os.environ.get("DRAFT_DEPTH", "0")) or None,
                help="proposed tokens per verification step (1-7)")
ap.add_argument("--sizing-json", default=None, help="write what loom-serve must hold resident (weights, workspace, recurrent state, KV bytes per position) to this file: the fit table's input")
ap.add_argument("--model-id", default=None, help="model id clients send (visible ASCII, no spaces); default: slug of cfg name")
a = ap.parse_args()

cfg = json.load(open(a.config))
import model_config  # noqa: E402
try:
    MODEL = model_config.check(cfg, a.config)
except model_config.ConfigError as e:
    sys.exit(str(e))
import catalog  # noqa: E402  (an architecture with a catalog package: hand-written programs instead of generated ones)
if (_cdir := catalog.find(cfg.get("arch"))):
    catalog.build(a, cfg, _cdir, a.tokenizer)
    sys.exit(0)
chat = cfg.get("chat")
if not chat:
    sys.exit("config has no 'chat' block: fill it from the model's chat template first (chat_probe.py)")
missing = [k for k in ("generation_prompt_plain", "call_format", "tool_item_prefix", "history_think_scope") if k not in chat]
if missing:
    sys.exit(f"chat block lacks {missing}: regenerate it with inspect_gguf.py / chat_probe.py")
KERNEL_CONTEXT, KERNEL_POOL = 262144, 1048576   # KERNEL_POOL: the pool the workspace probe (program_scratch) folds with
POOL_MAX = 2147483584   # the kernels' `llm.pool` range (config.decl @llm.pool in gen_llm.py); the SDK sizes the pool itself from --memory_bytes
# Speculative decoding is on by default when the checkpoint carries a drafter.
if os.environ.get("SPEC", "").lower() in ("0", "off", "no", "false", "none"):
    a.draft = "none"
a.drafter = a.drafter or (cfg.get("drafter") or {}).get("gguf")
if a.draft == "auto" and cfg.get("mamba2_layers"):   # Mamba2 layers have no speculative replay (gen_llm.py)
    a.draft = "none"
    if cfg.get("mtp"):
        print("speculative decoding off: Mamba2 layers have no speculative replay (the GGUF's MTP block is left out)")
if a.draft == "auto":   # the optimizer's measured choice (cfg["drafter"]["kind"]) wins; else MTP, else DFlash
    a.draft = (cfg.get("drafter") or {}).get("kind") or ("mtp" if cfg.get("mtp") else ("dflash" if a.drafter else
                                                        ("assist" if (cfg.get("assistant") or {}).get("gguf") else "none")))
if a.draft == "mtp" and not cfg.get("mtp"):
    sys.exit("--draft mtp: this GGUF has no NextN/MTP block (cfg.json has no 'mtp')")
if a.draft == "dflash" and not a.drafter:
    sys.exit("--draft dflash needs the drafter GGUF (--drafter PATH or cfg.json drafter.gguf)")
if a.draft == "dflash":
    import gen_dflash  # noqa: E402
    if (_why := gen_dflash.unsupported(a.drafter)):
        print(f"speculative decoding off: {os.path.basename(a.drafter)}: {_why}")
        a.draft = "none"
        cfg.pop("drafter", None)
_tuned = cfg.get("drafter") or {}
_depth = a.draft_depth or (_tuned.get("depth") if _tuned.get("kind") == a.draft else None) or 3   # the tuned depth
DRAFT = {"kind": a.draft, "depth": max(1, min(7, _depth))} if a.draft != "none" else None
# The model's generator choices (loom_next/choices: registry defaults, scope.json rules, llm_config "choices"): resolved once, exported
# as the environment gen_llm.py and the emitters read. A registered variable the caller set wins and marks the build dirty.
import kb_choices  # noqa: E402
CHOICES = kb_choices.resolve(cfg, DRAFT["kind"] if DRAFT else None, slug=a.slug)
CHOICES.export(os.environ)
RESOLVED = dict(CHOICES.block)
if a.prefill is None:
    _prune_shared = RESOLVED["choices"].get("prefill.prune_shared", {}).get("value", False)
    a.prefill = cfg.get("prefill_capacity") or (4096 if cfg.get("moe") else 2048 if cfg.get("arch") == "gemma4" and cfg.get("kv_shared_from") and _prune_shared else 1024)
if DRAFT and DRAFT["kind"] == "dflash":
    import gen_dflash  # noqa: E402
    _d = gen_dflash.config(a.drafter)
    DRAFT.update(gguf=os.path.abspath(a.drafter), layers=_d["layers"], kv_heads=_d["kv_heads"], head_dim=_d["head_dim"],
                 taps=len(_d["target_layers"]), block_size=_d["block_size"], **({"dspark": True} if _d.get("dspark") else {}))
    # Untuned: depth 3 (at most block - 1). Verifying up to 4 tokens per span keeps the 4-token matvec, the same
    # summation as 1-token decode, so drafting changes no output; deeper verification takes the f16 WMMA
    # GEMM, whose rounding can flip near-ties (MoE routing amplifies them).
    if not a.draft_depth and not (_tuned.get("kind") == "dflash" and _tuned.get("depth")):
        DRAFT["depth"] = min(3, _d["block_size"] - 1)
# F16 K (or V) bytes per KV position: the widest layer kind (Gemma-4: kv_heads x head_dim_swa on sliding layers,
# kv_heads_global x head_dim on global ones; gemma4-example gen_llm.py POS_BYTES)
pos_bytes = 2 * max(cfg["kv_heads"] * (cfg.get("head_dim_swa") or cfg["head_dim"]),
                    (cfg.get("kv_heads_global") or cfg["kv_heads"]) * cfg["head_dim"])
kv_layers = cfg.get("kv_layers", cfg["layers"])
kv_per_position = pos_bytes * 2 * kv_layers
if DRAFT and DRAFT["kind"] == "mtp":   # the MTP block's K/V shares the pool's pages
    kv_per_position += pos_bytes * 2 * len(cfg["mtp"]["layers"])
if DRAFT and DRAFT["kind"] == "dflash":   # so does the drafter's context K/V
    kv_per_position += DRAFT["kv_heads"] * DRAFT["head_dim"] * 2 * 2 * DRAFT["layers"]
if DRAFT and DRAFT["kind"] == "ngram":    # and the n-gram drafter's token history (one i32 per position)
    kv_per_position += 4
if DRAFT and DRAFT["kind"] == "assist":   # the Gemma-4 assistant reads the target's K/V (a 4-byte placeholder plane)
    if not (cfg.get("assistant") or {}).get("gguf"):
        sys.exit("--draft assist needs cfg.json assistant.gguf (find_drafter.py records it for gemma4 targets)")
    DRAFT["gguf"] = os.path.abspath(cfg["assistant"]["gguf"])
    kv_per_position += 4
from formats import memory_cap, split_parts  # noqa: E402
SAFETENSORS = (cfg.get("weights") or {}).get("format") == "safetensors" or bool(cfg.get("source", {}).get("kind") == "safetensors")
if SAFETENSORS:   # an HF safetensors checkpoint (inspect_safetensors.py): the files are parameter files, tensors by HF key
    GGUF_PARTS = [os.path.abspath(p) for p in (cfg.get("weights") or {}).get("files", [])]
    weights_bytes = sum(os.path.getsize(p) for p in GGUF_PARTS) if GGUF_PARTS and all(os.path.exists(p) for p in GGUF_PARTS) else cfg["source"]["bytes"]
else:
    GGUF_PARTS = split_parts(os.path.abspath(cfg["gguf"]))   # a split GGUF: every part is a parameter file
    weights_bytes = sum(os.path.getsize(p) for p in GGUF_PARTS)
if DRAFT and DRAFT["kind"] in ("dflash", "assist"):
    weights_bytes += os.path.getsize(DRAFT["gguf"])
if os.path.isfile((cfg.get("vision") or {}).get("mmproj") or ""):   # the image component's projector, while it encodes
    weights_bytes += os.path.getsize(cfg["vision"]["mmproj"])
# Hybrid models keep one recurrent slot (all gated delta-net layer states) per resident row, x2 for forks.
from gen_gdn import gdn_geometry  # noqa: E402
recurrent_bytes = gdn_geometry(cfg)["slot_bytes"] if cfg.get("recurrent_layers") else 0
if cfg.get("shortconv_layers"):  # LFM2 short-conv history lives in the recurrent slots too (gen_sconv.py)
    from gen_sconv import sconv_geometry  # noqa: E402
    recurrent_bytes += sconv_geometry(cfg)["slot_bytes"]
if cfg.get("mamba2_layers"):   # Mamba2 states and conv histories (gen_mamba2.py)
    from gen_mamba2 import mamba2_geometry  # noqa: E402
    recurrent_bytes += mamba2_geometry(cfg)["slot_bytes"]
if cfg.get("inkling2"):  # inkling2: every visit's conv history (gen_inkling2.py)
    from gen_inkling2 import geometry as inkling2_geometry  # noqa: E402
    recurrent_bytes += inkling2_geometry(cfg)["slot_bytes"]
def program_scratch(path, tokens, spans):
    """Bytes of scratch (buffer.alloca<global>) of the largest command program in an llm.loom, for an invocation of
    `tokens` tokens in `spans` spans. loom-serve charges the largest program's workspace against --memory_bytes at
    every admission, next to the weights and the request's KV pages. Allocations whose size this can't fold count 0."""
    config = {"tokens": tokens, "spans": spans, "epoch_tokens": tokens, "epoch_spans": spans, "width": 8,
              "context": KERNEL_CONTEXT, "pool": KERNEL_POOL}
    ops = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "scale": lambda x, y: x * y,
           "div": lambda x, y: x // y, "rem": lambda x, y: x % y, "min": min, "max": max,
           "uge": lambda x, y: x >= y, "ugt": lambda x, y: x > y, "ult": lambda x, y: x < y, "ule": lambda x, y: x <= y,
           "eq": lambda x, y: x == y, "ne": lambda x, y: x != y}
    expr = re.compile(r"\s+(%\w+) = (?:config\.get @llm\.(\w+)|(?:index|scalar)\.constant (-?\d+) "
                      r"|index\.(?:cmp )?(\w+),? (%\w+), (%\w+) |scf\.select (%\w+), (%\w+), (%\w+) "
                      r"|buffer\.alloca<global> align\(\d+\) (%\w+) )")
    best, total, env = 0, None, {}
    v = env.get
    for line in open(path):
        if line.startswith("command.def"):
            total = 0
            env.clear()
        elif line.startswith("}"):
            best, total = max(best, total or 0), None
        elif total is not None and (m := expr.match(line)):
            ssa, key, const, op, x, y, c, xt, xf, size = m.groups()
            if key:
                env[ssa] = config.get(key)
            elif const:
                env[ssa] = int(const)
            elif op:
                try:
                    env[ssa] = int(ops[op](v(x), v(y)))
                except (KeyError, TypeError, ZeroDivisionError):
                    env[ssa] = None
            elif c:
                env[ssa] = (v(xt) if v(c) else v(xf)) if v(c) is not None else max(v(xt) or 0, v(xf) or 0)
            else:
                total += v(size) or 0
    return max(best, total or 0)


pkg = os.path.abspath(a.package)
os.makedirs(os.path.join(pkg, "program"), exist_ok=True)
os.makedirs(os.path.join(pkg, "parameter"), exist_ok=True)

# 1. Kernel library + command program (first: its scratch counts in the memory budget below).
gen = os.path.join(pkg, "gen")
env = dict(os.environ, LLM_CONFIG=os.path.abspath(a.config), LLM_OUT=gen, LLM_TOKENIZER=os.path.abspath(a.tokenizer),
           LLM_DRAFT=json.dumps(DRAFT))
import build_draft  # noqa: E402
if DRAFT and cfg.get("recurrent_layers") and env.get("GDN_FOLD", "").strip().lower() not in ("", "0", "false", "no", "off"):
    from gen_gdn import FOLD_SPANS  # noqa: E402
    if a.rows > FOLD_SPANS:   # the fold banks hold FOLD_SPANS speculative spans (one per drafting row)
        sys.exit(f"decode.spec.gdn_fold holds {FOLD_SPANS} drafting rows; --rows {a.rows} needs it off")
import kits  # noqa: E402
if DRAFT and kits.of(cfg.get("arch")) == "inkling2":
    from gen_inkling2 import CAP_SPANS  # noqa: E402
    if a.rows > CAP_SPANS:   # @llm_verify's conv-history capture holds CAP_SPANS speculative spans (one per drafting row)
        sys.exit(f"inkling2's speculative capture holds {CAP_SPANS} drafting rows; --rows {a.rows} needs drafting off")
import inproc  # noqa: E402
inproc.run(os.path.join(HERE, "gen_llm.py"), [os.path.abspath(a.config)], env=env, capture=True)
os.replace(os.path.join(gen, "model.loom"), os.path.join(pkg, "program", "llm.loom"))
# Load-time weight policies of drafting (draft/prep_weights.py): a BF16/F16 drafter as Q8_0, the proposals' Q4_0 head.
POLICIES = []
for f, k in (("draft_weights.loom", "policy"), ("head_weights.loom", "head_policy")):
    if os.path.exists(os.path.join(pkg, f)):
        os.remove(os.path.join(pkg, f))
    if os.path.exists(os.path.join(gen, f)):
        os.replace(os.path.join(gen, f), os.path.join(pkg, f))
        DRAFT[k] = f
        POLICIES.append(f)
if os.path.exists(os.path.join(gen, "phead_main")):   # draft.propose.head_pieces: the proposal head's pieces are prepared by weights.loom
    os.remove(os.path.join(gen, "phead_main"))
    DRAFT["phead"] = "main"
# The largest program's scratch at a prefill-sized invocation (a drafting hybrid's @llm_verify keeps every token's
# gated delta-net inputs for the replay: 7 GB for 30 such layers at a 4096-token prefill), plus 3 GiB for the state
# storage, slab rounding and the workspace's own rounding. A fixed 3 GiB alone refused such a card's full-context
# request (503) at the memory_bytes printed here, on a fresh server.
workspace = program_scratch(os.path.join(pkg, "program", "llm.loom"), a.prefill, a.rows) + 3 * 2**30

native = cfg.get("context_length") or 32768
if native > KERNEL_CONTEXT and not a.context:
    print(f"NOTE: native context {native} exceeds the kernels' {KERNEL_CONTEXT}; using {KERNEL_CONTEXT}")
context = a.context or min(native, KERNEL_CONTEXT)
if a.memory_gib == "auto":
    cap, what, _ = memory_cap()   # 60 % of RAM or LOOM_MEMORY_CAP_GIB, minus LOOM_RESERVED_GIB (formats.py)
    if cap is not None and cap <= 0:
        sys.exit(f"the memory cap ({what}) leaves no memory")
    want_pool = context + max(65536, context // 4)
    need = weights_bytes + workspace + 2**30 + 2 * a.rows * recurrent_bytes + want_pool * kv_per_position
    a.memory_gib = round(min(need, cap) / 2**30, 1) if cap else 56.0
    print(f"memory budget {a.memory_gib} GiB (a {want_pool}-position pool needs {need / 2**30:.0f} GiB"
          + (f"; cap {what} = {cap / 2**30:.0f} GiB)" if cap else "; RAM unknown)"))
a.memory_gib = float(a.memory_gib)
budget = int(a.memory_gib * 2**30) - weights_bytes - workspace - 2 * a.rows * recurrent_bytes  # workspace, activations, recurrent state
if budget < (context + min(context // 4, 65536)) * kv_per_position:
    # A capped budget leaves the pool no headroom over the context, and a full-context request is charged the whole
    # pool plus ~0.5-1.7 GB more than this estimate (Gemma-4 26B/31B, capped at pool = context: refused with 503 on a
    # fresh server at the printed --memory_bytes, admitted 0.5-1 GB above it): reserve 2 GiB more workspace.
    workspace += 2 * 2**30
    budget -= 2 * 2**30
if context * kv_per_position > budget:
    fit = max(4096, (budget // kv_per_position) // 1024 * 1024)
    print(f"WARNING: context {context} needs {context * kv_per_position / 2**30:.1f} GiB of KV; {a.memory_gib} GiB budget fits {fit}")
    context = fit
# One full-context request plus headroom for other rows' retained history (2x for short contexts, 1.25x at 262k:
# a 2x pool at 262k was ~40 GiB of KV for a 27B, more than most single-user machines should reserve).
pool = a.pool or min(POOL_MAX, max(context, min(context + max(65536, context // 4), budget // kv_per_position)))
pool = max(pool, context)
# loom-serve rejects a pool its paged cache geometry can't represent ("source cache geometry cannot
# represent this pool", e.g. 43352): keep it a multiple of 1024 positions.
pool = max(pool // 1024 * 1024, -(-context // 1024) * 1024)
if pool < min(1.25 * context, context + 65536):
    print(f"WARNING: KV pool {pool} < 1.5x context {context}: a full-context request can fail with 503 while other rows "
          f"retain history (the full-context gate did on flint). Raise --memory-gib (a pool of context + 64k needs "
          f"~{(weights_bytes + (context + 65536) * kv_per_position) / 2**30 + 6:.0f} GiB) or lower --context.")
a.context, a.pool = context, pool
model_id = a.model_id or re.sub(r"[^A-Za-z0-9._/-]+", "-", cfg.get("name", "llm")).strip("-")

# 2. Serving glue from templates.
hx = lambda s: s.encode().hex()
thinking = chat.get("thinking", "toggle" if chat.get("starts_in_reasoning") else "never")
reasoning = {"toggle": (1, 1 | 16, 4 if chat.get("thinking_default", True) else 0), "always": (1, 0, 0), "never": (0, 0, 0)}[thinking]
# Reasoning instructions per effort (chat.reasoning_instructions, Qwen3.8): advertise the template's efforts
# (loom-serve levels: none=0 minimal=1 low=2 medium=3 high=4 xhigh=5 max=6; none = thinking off).
EFFORT_LEVELS = {"none": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}
instructions = chat.get("reasoning_instructions") if thinking != "never" else None
if instructions:
    efforts = (1 if thinking == "toggle" else 0) | sum(1 << EFFORT_LEVELS[e] for e in instructions if e in EFFORT_LEVELS)
    default_effort = EFFORT_LEVELS.get(chat.get("reasoning_effort_default"), 4) if chat.get("thinking_default", True) else 0
    reasoning = (1, efforts, default_effort)


JSON_CHAT_KEYS = ("system_preamble", "tools_in_user", "tools_indent", "tool_content_json", "calls_drop_content")


def check_chat():
    """The chat blocks templates/control.loom models: its variants combine only so."""
    lead, preamble = chat.get("system_lead"), "system_preamble" in chat
    role_suffixes = "system_suffix" in chat or "assistant_suffix" in chat
    if lead:
        assert not chat["tools_after_system"] and not chat.get("default_system"), "system_lead: tools before the system message only"
        assert not (instructions and not chat.get("reasoning_after_lead")), "system_lead: reasoning instructions go after the lead"
        assert not (chat.get("system_lead_after") and instructions), "system_lead_after with reasoning instructions"
    assert not (chat.get("tools_compact") and chat.get("tools_indent")), "tools_compact with tools_indent"
    if preamble or chat.get("tools_in_user"):
        assert chat.get("tools_in_user", False) <= preamble, "tools_in_user needs the always-printed system block (system_preamble)"
        assert not instructions, "system_preamble with reasoning instructions is not modeled"
        assert chat.get("tools_in_user") or chat["call_format"] == "none", "a preamble with tools in the system block is not modeled"
        assert not lead and not role_suffixes, "system_preamble with a system lead or role suffixes is not modeled"
    if chat["call_format"] == "json":
        assert thinking == "never", "call_format json with reasoning is not modeled (control_json.loom's output_next)"
    if chat.get("system_in_user"):
        assert not chat.get("default_system") and chat["call_format"] == "none" and not instructions and not lead, \
            "system_in_user: modeled for chat-only templates without a default system prompt"
        assert "system_suffix" not in chat, "system_in_user with a system_suffix is not modeled"
        assert not chat.get("tools_in_user"), "system_in_user with tools_in_user is not modeled"
    if "system_in_last_user" in chat:
        assert chat["call_format"] == "none" and not chat.get("default_system") and not instructions and not lead \
            and not preamble and not chat.get("system_in_user"), \
            "system_in_last_user: modeled for chat-only templates without a default or always-printed system block"
        assert not cfg.get("vision"), "system_in_last_user with image input is not modeled (images render per message)"
    if chat.get("user_think_off_marker"):
        assert chat["thinking"] == "toggle", "user_think_off_marker without a thinking toggle"
        assert not (chat.get("system_in_user") or chat.get("tools_in_user") or "system_in_last_user" in chat), \
            "user_think_off_marker: modeled for user messages rendered on their own"
    assert not (lead and role_suffixes), "system_lead with role suffixes is not modeled"
    assert not (chat.get("calls_drop_content") and chat.get("history_think_off") == "close"), \
        "calls_drop_content with history_think_off is not modeled"


def chat_switches():
    """What the // @@IF_CHAT:KEY@@ variants of templates/control.loom test: the chat block's fields, and
      instructions               chat.reasoning_instructions with thinking on (chat_probe.reasoning_instructions): chat_begin
                                 selects the request effort's text (@reasoning_instructions)
      instructions_in_block      ... and opens the system block with it, merging the first system message into that block
                                 (else chat.reasoning_after_lead: appended to the system lead)
      instructions_after         ... after the first system message instead (chat.reasoning_after_system, Inkling)
      system_lead(_after)        the first system block always opens (closes) with the template's default system prompt
                                 (chat_probe.system_lead, Spark-X2.5; system_lead_after: Qwythos), the system message merged
      has_system_preamble        Llama-3-style always-printed system block opening with chat.system_preamble (the tools
                                 open the first user message with chat.tools_in_user)
      system_always_merged       either of the two: the first system message always merges into chat_begin's block
      history_close              an assistant turn without reasoning renders think_close alone (history_think "close")
      think_before_empty         an empty think block in assistant turns before the last user query (history_think_before)
      has_think_empty            an empty think block spelled chat.think_empty (Granite 4.2), + think_empty_tail after reasoning
      has_default_system_tools   with tools and no system message, chat.default_system_tools replaces the default system prompt
      tools_xml                  tools declared as XML elements (tools_format "xml", Qwen3-Coder; templates/control_xml.loom)
      call_json                  bare JSON calls (templates/control_json.loom replaces render_tool, parse_tools, output_next)
      no_tools                   chat-only (call_format "none"): tools are never rendered nor parsed
      role_suffixes              system blocks and assistant turns close with chat.system_suffix / assistant_suffix (Laguna)
      history_think_off_close    with thinking off every assistant turn shows think_close alone (history_think_off "close")
      user_think_off_marker      with thinking off every user message ends with chat.user_think_off_marker (GLM '/nothink')
      history_suffix             the suffix opens with the turn's stop token (ChatML "<|im_end|>\\n"): a closed turn's
                                 canonical history ends after the stop, as loom-serve fed it
    """
    lead = bool(chat.get("system_lead"))
    return dict(chat,
                instructions=bool(instructions),
                instructions_in_block=bool(instructions) and not chat.get("reasoning_after_lead"),
                instructions_after=bool(instructions) and bool(chat.get("reasoning_after_system")),
                system_lead=lead,
                system_lead_after=lead and bool(chat.get("system_lead_after")),
                has_system_preamble="system_preamble" in chat,
                system_always_merged=lead or "system_preamble" in chat,
                history_close=chat.get("history_think") == "close",
                think_before_empty=chat.get("history_think_before") == "empty",
                has_think_empty="think_empty" in chat,
                has_default_system_tools="default_system_tools" in chat,
                tools_xml=chat.get("tools_format") == "xml",
                call_json=chat["call_format"] == "json",
                no_tools=chat["call_format"] == "none",
                role_suffixes="system_suffix" in chat or "assistant_suffix" in chat,
                history_think_off_close=chat.get("history_think_off") == "close",
                history_suffix=bool(chat["terminal"]) and chat["suffix"].startswith(chat["terminal"])
                and chat["suffix"] != chat["terminal"] and "assistant_suffix" not in chat)


def control_text(text):
    """templates/control.loom for the chat block: its variants, then the tool helpers it uses (templates/control_xml.loom,
    control_json.loom)."""
    check_chat()
    text = chat_variants(text, chat_switches())
    if chat.get("tools_format") == "xml":
        text += open(os.path.join(HERE, "templates", "control_xml.loom"), encoding="utf-8").read()
    if chat["call_format"] == "json" or any(k in chat for k in JSON_CHAT_KEYS):
        text += chat_variants(open(os.path.join(HERE, "templates", "control_json.loom"), encoding="utf-8").read()) \
            .replace("@@HEX_JSON_CALL_PREFIX@@", hx(chat.get("call_prefix_token", ""))) \
            .replace("@@TOOLS_INDENT@@", str(chat.get("tools_indent") or 4)) \
            .replace("@@HEX_JSON_CALL_MIDDLE@@", hx('", "' + chat.get("call_arguments_key", "arguments") + '": ')) \
            .replace("@@HEX_JSON_ARGUMENTS_FIELD@@", hx('"' + chat.get("call_arguments_key", "arguments") + '"'))
    return text


def chat_subs():
    """The control.loom placeholders of the chat variants (beside @@HEX_CHAT:KEY@@, the hex of chat[KEY])."""
    s = {"@@HEX_SYSTEM_SUFFIX@@": hx(chat.get("system_suffix", chat["suffix"])),
         "@@HEX_ASSISTANT_SUFFIX@@": hx(chat.get("assistant_suffix", chat["suffix"])),
         "@@HEX_SYSTEM_PREAMBLE_TOOLS@@": hx(chat.get("system_preamble_tools", chat.get("system_preamble", "")))}
    if instructions:   # @reasoning_instructions: a name / text pair per effort the template knows
        names = list(instructions)
        s["@@HEX_REASONING_DEFAULT@@"] = hx(instructions[chat["reasoning_effort_default"]])
        s["@@REASONING_RODATA@@"] = "".join(f'global.rodata.def @reasoning_name_{i} = bytes("{hx(e)}")\n\n'
                                            f'global.rodata.def @reasoning_text_{i} = bytes("{hx(instructions[e])}")\n\n'
                                            for i, e in enumerate(names))
        s["@@REASONING_SELECT@@"] = "".join(f"""    %name_{i} = global.load @reasoning_name_{i} : buffer
    %match_{i} = func.call @equal(%name, %name_{i}) : (buffer, buffer) -> (i1)
    %text_{i} = global.load @reasoning_text_{i} : buffer
    %selected_{i} = scf.select %match_{i}, %text_{i}, %selected_{i - 1 if i else 'default'} : buffer
""" for i in range(len(names)))
        s["@@REASONING_LAST@@"] = str(len(names) - 1)
    return s


def chat_variants(text, fields=None):
    """TEXT with the variants for what the template's derived chat block says (FIELDS, default the chat block): the
    lines between '// @@IF_CHAT:KEY@@' and '// @@END_CHAT@@' (or '// @@ELSE_CHAT@@', which starts the other branch)
    are kept when fields[KEY] is true, or with '// @@IF_CHAT:KEY!=OTHER@@' when the two fields differ. The marker
    lines go, so a block that needs no variant compiles to the same program as before the variant was added."""
    fields = chat if fields is None else fields
    out, keep = [], [True]
    for line in text.splitlines(keepends=True):
        m = re.match(r"\s*// @@(IF_CHAT:([\w!=]+)|ELSE_CHAT|END_CHAT)@@\s*$", line)
        if not m:
            out += [line] if all(keep) else []
        elif m.group(2):
            a, _, b = m.group(2).partition("!=")
            keep.append(fields.get(a) != fields.get(b) if b else bool(fields.get(a)))
        elif m.group(1) == "ELSE_CHAT":
            keep[-1] = not keep[-1]
        else:
            keep.pop()
    assert len(keep) == 1, "unbalanced // @@IF_CHAT@@ markers"
    return "".join(out)


B = lambda v: "true" if v else "false"
CALL_FORMATS = {"none": 0, "hermes": 1, "qwen_xml": 2, "glm": 3, "pythonic": 4, "json": 5}   # none: chat-only; json: templates/control_json.loom
# A chat format the generic control functions can't express (Glimmer's ATEM channels, harmony, Gemma 4):
# chat/<call_format>.loom, whose public chat functions replace the generic ones (renamed
# @generic_<fn>, still callable), and optionally chat/<call_format>_rodata.py (a rodata(chat) returning its
# string constants). In it, @@HEX_CHAT:<key>@@ is the hex of chat[<key>]; chat.base_call_format (default
# hermes) is the tool-call format the generic functions use underneath. See chat/atem.loom.
# Its lines may hold variants for what the derived chat block says (chat_variants: // @@IF_CHAT:KEY@@ markers).
# A channel format (Glimmer's ATEM, harmony) builds on templates/control_channels.loom (output_next, parse_tools and
# helpers over the format's @ch_ hooks), appended when the format uses it.
custom_chat = os.path.join(HERE, "chat", chat["call_format"] + ".loom")
custom_chat = custom_chat if chat["call_format"] not in CALL_FORMATS and os.path.exists(custom_chat) else None
subs = {
    "@@POS_BYTES@@": str(pos_bytes), "@@PLANES@@": str(2 * kv_layers), "@@BLOCK_BYTES@@": str(16 * pos_bytes),
    "@@RECURRENT_BYTES@@": str(recurrent_bytes or 4),
    "@@LOGIT_REGION@@": "32768", "@@LOGIT_ROW_BYTES@@": str(((cfg["vocab"] + 127) // 128) * 512),   # gen_llm.LOGITS_OFFSET / CHUNKS * 512
    "@@MAX_CONTEXT@@": str(a.context), "@@TERMINAL@@": chat["terminal"], "@@HEX_TERMINAL@@": hx(chat["terminal"]),
    "@@HEX_UNSUPPORTED@@": hx(f"llm requires pooled epochs without MTP, at most 128 shapes and a context of at most {a.context}"),
    "@@HEX_NAME@@": hx(model_id),
    "@@HEX_SYSTEM_PREFIX@@": hx(chat["system_prefix"]), "@@HEX_USER_PREFIX@@": hx(chat["user_prefix"]),
    "@@HEX_ASSISTANT_PREFIX@@": hx(chat["assistant_prefix"]), "@@HEX_SUFFIX@@": hx(chat["suffix"]),
    "@@HEX_THINK_OPEN@@": hx(chat.get("think_open", "")), "@@HEX_THINK_CLOSE@@": hx(chat.get("think_close", "")),
    "@@HEX_GENERATION_PROMPT@@": hx(chat["generation_prompt"]),
    "@@HEX_GENERATION_PROMPT_PLAIN@@": hx(chat["generation_prompt_plain"]),
    "@@START_STATE@@": "1" if chat.get("starts_in_reasoning") else "0",
    "@@HEX_THINK_END@@": hx(chat.get("think_end", "</think>")),
    "@@HEX_DEFAULT_SYSTEM@@": hx(chat.get("default_system", "")), "@@HEX_BOS@@": hx(chat.get("bos", "")),
    "@@HEX_TOOLS_PREFIX@@": hx(chat["tools_prefix"]), "@@HEX_TOOLS_SUFFIX@@": hx(chat["tools_suffix"]),
    "@@HEX_TOOL_LINE_PREFIX@@": hx(chat.get("tool_line_prefix", "\n")),
    "@@HEX_TOOL_SEPARATOR@@": hx(chat.get("tool_separator", "")),
    "@@HEX_CALLS_OPEN@@": hx(chat.get("calls_open", "")), "@@HEX_CALLS_CLOSE@@": hx(chat.get("calls_close", "")),
    "@@HEX_CALL_END@@": hx(chat.get("call_end", "")), "@@HEX_STOP_AFTER_CALLS@@": hx(chat.get("stop_after_calls", "")), "@@HEX_STOP_AFTER_ANSWER@@": hx(chat.get("stop_after_answer", "")),
    "@@HEX_TOOLS_SYSTEM_SEPARATOR@@": hx(chat["tools_system_separator"]),
    "@@HEX_TOOL_TURN_PREFIX@@": hx(chat["tool_turn_prefix"]), "@@HEX_TOOL_ITEM_PREFIX@@": hx(chat["tool_item_prefix"]),
    "@@HEX_TOOL_ITEM_SUFFIX@@": hx(chat["tool_item_suffix"]), "@@HEX_TOOL_TURN_SUFFIX@@": hx(chat["tool_turn_suffix"]),
    "@@HEX_CONTENT_CALL_SEPARATOR@@": hx(chat["content_call_separator"]), "@@HEX_CALL_SEPARATOR@@": hx(chat["call_separator"]),
    "@@HEX_CALL_MARKER@@": hx(chat.get("call_marker", "<tool_call>")),
    "@@DEFAULT_TEMPERATURE@@": repr(float(a.temperature)), "@@DEFAULT_TOP_P@@": repr(float(a.top_p)), "@@DEFAULT_TOP_K@@": str(a.top_k),
    "@@CALL_FORMAT@@": str(CALL_FORMATS[chat.get("base_call_format", "hermes") if custom_chat else chat["call_format"]]),
    "@@TOOLS_AFTER_SYSTEM@@": B(chat["tools_after_system"]), "@@TOOLS_FUNCTION_ONLY@@": B(chat["tools_function_only"]),
    "@@TRIM_CONTENT@@": B(chat["trim_content"]),
    "@@HISTORY_THINK_ALWAYS@@": B(chat["history_think"] == "always"),
    "@@HISTORY_THINK_ALL@@": B(chat["history_think_scope"] == "all"),
    "@@THINK_TOGGLE@@": B(thinking == "toggle"), "@@THINK_DEFAULT@@": B(chat.get("thinking_default", thinking != "never")),
    "@@REASONING_SUPPORTED@@": str(reasoning[0]), "@@REASONING_EFFORTS@@": str(reasoning[1]), "@@REASONING_DEFAULT@@": str(reasoning[2]),
    "@@CHAT_COMMENT@@": json.dumps({k: v for k, v in chat.items() if not k.startswith("tools_")})[:400].replace("\n", " "),
    **chat_subs(),
}
for name in ("prepare", "control", "storage", "service"):
    text = open(os.path.join(HERE, "templates", name + ".loom"), encoding="utf-8").read()
    if name == "control":
        text = control_text(text)
    if name == "control" and custom_chat:
        for fn in ("chat_begin", "chat_message", "chat_end", "render_tool", "parse_tools", "output_next", "complete_text"):
            text = text.replace(f"func.def public @{fn}(", f"func.def @generic_{fn}(")
        rodata_py = custom_chat[:-len(".loom")] + "_rodata.py"
        if os.path.exists(rodata_py):
            sys.path.insert(0, os.path.dirname(rodata_py))
            text += "\n" + __import__(os.path.basename(rodata_py)[:-3]).rodata(chat)
        kit_chat = open(custom_chat, encoding="utf-8").read()
        if "@ch_" in kit_chat:   # a channel format (<|start|>HEADER<|message|>TEXT): templates/control_channels.loom
            text += "\n" + open(os.path.join(HERE, "templates", "control_channels.loom"), encoding="utf-8").read()
        text += "\n" + chat_variants(kit_chat)
    if name == "control" and "system_in_last_user" in chat:   # templates/control_last_user.loom wraps the generic chat
        for fn in ("chat_begin", "chat_message", "chat_end"):
            text = text.replace(f"func.def public @{fn}(", f"func.def @generic_{fn}(")
        text += open(os.path.join(HERE, "templates", "control_last_user.loom"), encoding="utf-8").read()
    if name == "control":
        text = re.sub(r"@@HEX_CHAT:(\w+)@@", lambda m: hx(chat.get(m.group(1), "")), text)
    if name == "storage" and (cfg.get("vision") or {}).get("mrope"):   # M-RoPE span offsets after the plan
        import build_vision
        text = build_vision.mrope_storage(text)
    if name == "control" and cfg.get("vision"):   # image input (vision/README.md)
        import build_vision, encoder as vision_encoder
        vision_cfg = vision_encoder.config_st(cfg["vision"]) if cfg["vision"].get("source") == "safetensors" else vision_encoder.config(cfg["vision"]["mmproj"])
        text = build_vision.patch_control(text, custom_chat, cfg["vision"], vision_cfg)
    if DRAFT:   # speculative decoding glue (draft/build_draft.py)
        text = {"prepare": lambda t: build_draft.patch_prepare(t, DRAFT, cfg), "storage": lambda t: build_draft.patch_storage(t, cfg, DRAFT),
                "control": lambda t: build_draft.patch_control(t, cfg, DRAFT)}.get(name, lambda t: t)(text)
    if name in ("storage", "control", "prepare") and os.environ.get("LLM_LOGITS", "1") == "0":   # choice feature.logits_export off: no logits readback in the package
        text = re.sub(r"(?s)\n?[ ]*// logits:begin\n.*?// logits:end\n", "\n", text)
    for k, v in subs.items():
        text = text.replace(k, v)
    assert "@@" not in text, (name, [l for l in text.splitlines() if "@@" in l])
    open(os.path.join(pkg, "program", name + ".loom"), "w", encoding="utf-8", newline="\n").write(text)
# the weight policy: a safetensors checkpoint's bf16 norms / A_log / dt_bias / conv1d are converted to f32 at load (gen_llm.py writes it)
_policy = os.path.join(gen, "weights.loom")
open(os.path.join(pkg, "weights.loom"), "w", encoding="utf-8", newline="\n").write(
    open(_policy if os.path.exists(_policy) else os.path.join(HERE, "templates", "weights.loom"), encoding="utf-8").read())
VISION_POLICY = []
if (cfg.get("vision") or {}).get("source") == "safetensors":   # the tower's bf16 biases / norms / positions are converted to f32 at load (vision/st_source.py)
    import st_source
    import prep_weights
    _entries = {k_: ("bf16e", "f32_copy", n_) for k_, n_ in st_source.prepared(cfg["vision"]).items()}
    if _entries:
        open(os.path.join(pkg, "vision_weights.loom"), "w", encoding="utf-8", newline="\n").write(
            prep_weights.policy(_entries, "the image tower's bf16 biases, norms and position table"))
        VISION_POLICY = ["vision_weights.loom"]
        _llm = os.path.join(pkg, "program", "llm.loom")   # the converter (its stage program is a root of the policy): the text generator emits it when it converts anything
        if "llm_prep_bf16e_f32_copy" not in open(_llm, encoding="utf-8").read():
            open(_llm, "a", encoding="utf-8", newline="\n").write("\n" + prep_weights.library({("bf16e", "f32_copy")}))

# 3. Tokenizer. loom-serve strips *special* added tokens from decoded text; any
# structural token the control program must see in the output (channel tags,
# e.g. Glimmer's <|start|>/<|message|>) is listed in chat.nonspecial_tokens.
tok = json.load(open(a.tokenizer, encoding="utf-8"))
keep = set(chat.get("nonspecial_tokens", []))
for t in tok.get("added_tokens", []):
    if t["content"] in keep:
        t["special"] = False
    elif t["content"] == chat.get("terminal"):   # the stop token is stripped like <|im_end|> (Laguna's </assistant> is a
        t["special"] = True                      # plain added token in tokenizer.json, a control token in the GGUF)
# loom-serve's tokenizer (hrx-loom 0.1.0) emits garbage after 64 pieces when a later pre-tokenizer Sequence stage splits
# them further after an individual-digits `Digits` stage (Spark-X: Split \p{N}{1,3}, Splits, Digits, ByteLevel; Mellum:
# Digits, ByteLevel). Digits(individual) is the same as an Isolated Split on \p{N}, which loom-serve handles. When stage 0
# isolates numeric runs and only Splits come before the one Digits stage, splitting each numeric char at stage 0
# instead gives the same pieces (the Splits in between only see numeric runs whole, and Digits still runs on raw text,
# before ByteLevel); otherwise the Digits stage is replaced in place.
pre = tok.get("pre_tokenizer") or {}
stages = pre.get("pretokenizers") or []
digits = [i for i, p in enumerate(stages) if p.get("type") == "Digits" and p.get("individual_digits")]
if pre.get("type") == "Sequence" and digits:
    folded = json.loads(json.dumps(tok))
    fs = folded["pre_tokenizer"]["pretokenizers"]
    isolate = {"type": "Split", "pattern": {"Regex": "\\p{N}"}, "behavior": "Isolated", "invert": False}
    if len(digits) == 1 and all(p.get("type") == "Split" for p in stages[:digits[0]]) and \
            stages[0].get("behavior") == "Isolated" and not stages[0].get("invert") and \
            re.fullmatch(r"\\p\{N\}(\{1,\d+\}|\+)?", stages[0].get("pattern", {}).get("Regex", "")):
        fs[0] = dict(fs[0], pattern=isolate["pattern"])
        del fs[digits[0]]
    else:
        for i in digits:
            fs[i] = isolate
    try:
        from tokenizers import Tokenizer
    except ImportError:
        Tokenizer = None
    if Tokenizer:   # the rewrite must not change a single token
        probe = ("Prices: 12345 and 7.5%, x\u00b2 + \u0663\u0664 = \u2167; \u4ef7\u683c\u662f42\u5143 \u3072\u3089\u304c\u306a "
                 "\u043f\u0440\u0438\u0432\u0435\u0442 \u4e32 123\n"
                 'def f(x):\n    return x**2  # 0x1F\n{"a": [1, 22, 333], "b": {"c": "d4e5"}}  \t\n  7 \n\n 8')
        enc = lambda t: Tokenizer.from_str(json.dumps(t)).encode(probe, add_special_tokens=False).ids
        assert enc(tok) == enc(folded), "Digits rewrite changed the tokenization"
    tok = folded
    print("tokenizer: individual-digits pre-tokenizer rewritten as an Isolated \\p{N} Split (same tokens; loom-serve tokenizer)")
from runtime_tokenizer import rewrite_tokenizer  # noqa: E402  forms the runtime loads, same tokenization
rewrite_tokenizer(tok)
json.dump(tok, open(os.path.join(pkg, "tokenizer.json"), "w", encoding="utf-8"), ensure_ascii=False)

# 4. Weights (symlink; hard link on Windows without Developer Mode) and the package card.
for part in GGUF_PARTS:
    link = os.path.join(pkg, "parameter", os.path.basename(part))
    if os.path.lexists(link):
        os.remove(link)
    try:
        os.symlink(part, link)
    except OSError:  # Windows needs Developer Mode (or admin) for symlinks
        try:
            os.link(os.path.realpath(part), link)
        except OSError as e:
            sys.exit(f"cannot link {part} into {link} ({e}): enable Windows Developer Mode, or put the package on the GGUF's drive")
card = {
    "schema_version": 1,
    "model": {"id": model_id, "name": f"{cfg.get('name', 'llm')} (Loom port, {'safetensors' if SAFETENSORS else 'GGUF'})"},
    "programs": {"source": {
        # llm_config.json rides as data so loom-fetch delivers it: a host that samples from the logits reads the
        # model's chat dialect (tool-call format, reasoning markers) from it for its grammars.
        "inputs": [{"path": "program/prepare.loom", "data": ["weights.loom"] + VISION_POLICY + POLICIES + ["llm_config.json"]},
                   "program/control.loom", "program/storage.loom", "program/service.loom"],
        "libraries": ["program/llm.loom"]}},
    "services": {"chat": {"kind": "text", "version": 1}},
    "variants": {"gguf": {"services": {"chat": {
        "programs": ["source"], "config": {"llm.card": True, **({"llm.logits": False} if os.environ.get("LLM_LOGITS", "1") != "0" else {})},   # llm.logits: key present = the package supports the logits readback (feature.logits_export)
        "parameters": {"model": {"files": [{"path": f"parameter/{os.path.basename(p)}", "format": "safetensors" if SAFETENSORS else "gguf"} for p in GGUF_PARTS]}},   # the variant key stays "gguf" (card tooling addresses it)
        "tokenizers": {"text": "tokenizer.json"}}}}},
    "presets": {"chat": {"service": "chat", "variant": "gguf", "programs": "source", "execution": {
        "rows": a.rows, "context_capacity": a.context,
        "prefill_capacity": a.prefill, "max_tokens": a.max_tokens}}},
}
if DRAFT:
    ex = card["presets"]["chat"]["execution"]
    card["presets"]["chat"]["execution"] = build_draft.card_execution(ex, DRAFT)
    card = build_draft.card_drafter(card, pkg, DRAFT)
if cfg.get("vision"):
    if SAFETENSORS and cfg["vision"].get("source") == "safetensors":   # the tower is read from the checkpoint's own files
        cfg["vision"] = dict(cfg["vision"], parameter_files=[os.path.basename(p) for p in GGUF_PARTS])
    card = build_vision.write_component(pkg, card, cfg["vision"], vision_cfg)
import dual_target  # noqa: E402
a.prefill_r9700 = a.prefill_r9700 or cfg.get("prefill_capacity_r9700")
chunks = {**(cfg.get("prefill_capacity_device") or {}), **({"radeon-r9700": a.prefill_r9700} if a.prefill_r9700 else {})}
for item in a.prefill_device:   # DEVICE=N: the command line wins over the cfg
    dev, _, n = item.partition("=")
    if dev not in dual_target.PRESET_SUFFIXES or not n.isdigit():
        sys.exit(f"--prefill-device {item}: expected DEVICE=N with DEVICE one of {', '.join(dual_target.PRESET_SUFFIXES)}")
    chunks[dev] = int(n)
for dev, n in chunks.items():
    if n and n != a.prefill:
        import copy
        first = next(iter(card["presets"]))
        alt = copy.deepcopy(card["presets"][first])
        alt["execution"]["prefill_capacity"] = n
        card["presets"][f"{first}{dual_target.PRESET_SUFFIXES[dev]}"] = alt
# The per-device presets (presets.py): what stays resident at a preset's prefill chunk and rows, as the devices' memory fit counts it
# (the image producer's scratch is 0.65 x the projector: Glimmer-30B served 48k tokens but failed images at 64k on 34 GB).
import presets  # noqa: E402
_mmproj = os.path.getsize(cfg["vision"]["mmproj"]) if os.path.isfile((cfg.get("vision") or {}).get("mmproj") or "") else 0
_llm = os.path.join(pkg, "program", "llm.loom")


def resident(prefill, rows):
    prefill, rows = prefill or a.prefill, rows or a.rows
    fixed = int(weights_bytes + program_scratch(_llm, prefill, rows) + 2 * rows * recurrent_bytes + 0.65 * _mmproj)
    return fixed, kv_per_position, min(native, KERNEL_CONTEXT)


card, served = presets.add(card, cfg, a.slug, DRAFT["kind"] if DRAFT else None, resident)
# Dual-target (RDNA3 + RDNA4) programs: every program file that has a `K_rdna4` twin kernel selects it per device
# (dual_target.py; LOOM_RDNA4=0 turns it off, and files without twins are left as they are).
dual_target.apply_dir(os.path.join(pkg, "program"))
json.dump(card, open(os.path.join(pkg, "model.json"), "w"), indent=1)
# The benchmark scripts read the chat format and model id from here.
bench = {k: v for k, v in cfg.items() if k != "tensors"}
bench["model_id"] = card["model"]["id"]
bench["draft"] = dict(DRAFT, gguf=os.path.basename(DRAFT["gguf"])) if DRAFT and DRAFT.get("gguf") else DRAFT
# What generated the programs (provenance.py): the loom-next commit of the generator, the architecture's kit and the Loom SDK.
import kits  # noqa: E402
from provenance import SDK_PIN, generator_stamp  # noqa: E402
bench["generator"] = generator_stamp(kits.of(cfg.get("arch")))
bench["sdk"] = dict(SDK_PIN)   # the SDK these programs need (a pin-less package means 0.1.0)
if RESOLVED["dirty"]:   # registered choices the caller set in the environment: not reproducible from the choices
    bench["generator"]["dirty_choices"] = RESOLVED["dirty"]
bench["resolved"] = {k: v for k, v in RESOLVED.items() if k != "dirty"}
json.dump(bench, open(os.path.join(pkg, "llm_config.json"), "w"), indent=1)
kv = a.pool * kv_per_position
need = weights_bytes + kv + workspace + 2 * a.rows * recurrent_bytes
# info.json: the Quick start of every GPU the package serves on, which launchers (Lemonade) start loom-serve with
json.dump(presets.info(card, served, weights_bytes, (need // 10**9 + 1) * 10**9), open(os.path.join(pkg, "info.json"), "w"), indent=1)
if a.sizing_json:
    json.dump({"weights_bytes": weights_bytes, "workspace_bytes": workspace, "recurrent_bytes": 2 * a.rows * recurrent_bytes,
               "scratch_bytes": max(0, workspace - 3 * 2**30),
               "mmproj_bytes": os.path.getsize(cfg["vision"]["mmproj"]) if os.path.isfile((cfg.get("vision") or {}).get("mmproj") or "") else 0,
               "kv_bytes_per_position": kv_per_position, "context": a.context, "native_context": native, "pool": a.pool,
               "rows": a.rows, "draft": DRAFT["kind"] if DRAFT else None}, open(a.sizing_json, "w"), indent=1)
print("package:", os.path.join(pkg, "model.json"), f"(model id {model_id!r})")
print("speculative decoding:", f"{DRAFT['kind']} drafter, depth {DRAFT['depth']}" if DRAFT else "off")
print(f"context {a.context} tokens (native {native}), KV pool {a.pool} positions = {kv / 2**30:.1f} GiB, weights {weights_bytes / 2**30:.1f} GiB"
      f", workspace {workspace / 2**30:.1f} GiB"
      + (f", recurrent state {recurrent_bytes / 2**20:.1f} MiB per row" if recurrent_bytes else ""))
print(f"serve with --memory_bytes={need // 10**9 + 1}000000000"
      " (too small shows up as 503 'retained state leaves insufficient completion capacity')")
