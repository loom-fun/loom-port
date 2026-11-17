# loom-reuse: port models to Loom by reusing what loom-fun already published

**Converted 45/51 models with no LLM in the loop.** Each of the 51 models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was hidden from the corpus in turn and rebuilt using only
the other 50. In 45 cases the result was byte-identical to the package the normal, LLM-reviewed porting flow produced.
Of the other 6, 5 were flagged as "needs an LLM" *before* building, so they were never silently wrong.

It also works on models loom-fun never published, end to end on a real GPU:

| model (not in the corpus) | LLM needed? | build time | GPU correctness gates vs llama.cpp |
|---|---|---|---|
| `bartowski/Qwen2.5-3B-Instruct-GGUF` (a size no corpus model has) | **no** | 55 s | all pass |
| `unsloth/Llama-3.2-1B-Instruct-GGUF` (64-dim heads, new for interleaved RoPE) | one ~10-line kit fix | 60 s | all pass |

Instead of porting each new model from scratch with an LLM, this tool starts by saying how much is already done:

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already published, 21% re-specialized by the kit, 0% new
config  : kit starter inspect_gguf.py + 0 learned review rule(s) []
verdict : NO LLM - build with the kit, then the golden/e2e check (all kernels have published twins)
```

When nothing is new, it builds the package without calling an LLM at all. When something is new, the LLM gets a short,
precise to-do list instead of a whole port.

---

## How it works, in simple words

### The key observation

A published Loom package looks like thousands of hand-written kernels. In practice it is the output of a
deterministic generator (the `loom-port-llm` kit) fed with two inputs:

```
package = kit( GGUF header , reviewed llm_config.json )
```

The `llm_config.json` is almost entirely what the kit's own `inspect_gguf.py` reads from the GGUF header. The porting
LLM ("the reviewer") changed it only slightly: across all 51 models, reviewers changed just **26 config keys in
total**, and **16 of those were the same fix** (`mrope` for Qwen vision models).

So the real value of loom-fun isn't the kernel text. It's a dataset of answers to *"what did the reviewer correct
for this kind of model?"*, plus a library of kernels already validated on hardware.

### The approach: learn the reviewer

1. **Read the header only.** The tool fetches the first few MB of the GGUF over HTTP, with no weight download, and
   runs the kit's `inspect_gguf.py` on it. That gives a draft config.
2. **Apply learned corrections.** From the 51 published models it learns rules such as "for architecture X, reviewers
   always set key K to value V". A rule is kept only if at least 2 models support it, they all agree, and a reviewer
   actually changed that key. Chat-template fixes are learned the same way.
3. **Refuse to guess on anything new.** Two safety gates stop the tool from copying a rule onto a model it doesn't fit:
   * *Novelty gate:* if the new model has a header key none of the rule's source models had, the tool flags it
     instead of applying the rule.
   * *Implication gate:* if 80%+ of models with header key H needed a correction K, a new model with H but no K is
     flagged.

   The kit's own `WARNING` and `chat FAIL` lines also count as flags.
4. **Build with the kit.** Packaging choices (presets, context size, and so on) are copied from the closest published
   sibling. Then the kit generates the package. No LLM is involved.
5. **Check against the published kernels.** Every generated kernel is hashed and compared with the published ones. A
   kernel that matches a published, GPU-validated one inherits that trust; only the new ones still need checking. The
   whole package is then checked on the GPU against llama.cpp.

If any flag fires, the tool stops and prints exactly what an LLM (or a human) needs to look at.

### What didn't work (and why that matters)

| idea | result |
|---|---|
| Splice published kernel text into new models | 83% of kernels already exist byte-for-byte, but sizes are baked into them, so splicing doesn't produce a new package |
| Learn each kernel's numbers as formulas of the config | +1%; the numbers come from generator logic, not from simple formulas |
| Copy the closest sibling's config | only 25/51 correct; too coarse |
| Rerun the kit on the raw header with no corrections | only 20/51 correct; the reviewer's corrections matter |
| **Header + learned review corrections + gates** | **45/51 correct, 5 of the other 6 flagged in advance, 0 wrong rules applied** |

The kernel-hash coverage from the first idea is what produces the "N% of kernels already published" banner. Computed
from the header alone, it has a rank correlation of 0.85 with real reuse.

---

## Results in detail

### Leave-one-out over the loom-fun corpus (51 models)

| measurement | result |
|---|---|
| rebuild from each model's own reviewed config (control: is the kit deterministic?) | 50/51 byte-identical |
| rebuild from header + rules learned from the *other* 50 models | **45/51 identical to the control** |
| of the 6 misses, flagged before building | 5 |
| the 6th miss | a speed knob: correct output, different kernels |
| learned rules that were wrong when applied | 0 |

### New models, run on a Strix Halo GPU (Radeon 8060S, gfx1151, Ubuntu 24.04, `hrx-loom` 0.1.0)

Reference: llama.cpp ROCm b1378 on the same GGUF. Gates are the standard `loom-benchmark/scripts/gates.sh`.

**Qwen2.5-3B-Instruct Q4_K_M.** No LLM. 251 kernels and programs, 200 identical to published ones; the 51 new ones
are attention for the 8:1 head ratio and matvecs for the 11008-wide FFN.

| gate level | result | detail |
|---|---|---|
| dev | consistency, agent, golden, compare, sampling: **all pass** | 6 tool-calling turns, 0 failing |
| fast | consistency, golden, compare: **all pass** | 23 prompts up to 16,109 tokens, 10 token-for-token identical, 0 bad |

**Llama-3.2-1B-Instruct Q4_K_M.** The triage said 95% covered with no flags, but the kit's interleaved RoPE only
supported 128-dim heads. A ~10-line generalization fixed it (published 128-dim kernels unchanged). After that: 219
kernels and programs, 201 identical to published.

| gate level | result | detail |
|---|---|---|
| dev | all pass | 12/14 replies token-for-token identical to llama.cpp |
| fast | all pass | 24 prompts up to 32,049 tokens, 17 identical, 0 bad |

Timing after the GGUF is available: ~1 minute to build, ~3 s for `loom-serve` to compile and register, ~40 s per gate
level.

### Honest limits

* 45/51 measures *reproducing what the reviewed flow produced*, not new hardware runs for each of the 45. The GPU runs
  above are the end-to-end evidence.
* On a sample of 9 models from outside the corpus, about 3 got a "no LLM" verdict. The rest were flagged for real new
  work (new ops, unsupported RoPE scaling, new architectures).
* The header-only banner can over-promise. Llama-3.2-1B looked "0% new" but hit a kit limit. Fix: dry-run the
  generator during triage (seconds) before printing the verdict.
* 51 models is a small corpus. Rule support is thin, and precision should be re-measured as the hub grows.
* The packages target `hrx-loom` 0.1.0, the version loom-fun's models use.

---

## How to run

### Setup

```bash
git clone https://github.com/danielholanda/loom-next && cd loom-next
# the kit + fleet header dumps, at the commit these results were measured on, plus the interleaved-RoPE fix
git clone https://github.com/loom-fun/loom-skills
git -C loom-skills checkout 8467b588de4a94d9e97b7fe4f5f9d650ed8de28f
git -C loom-skills apply ../explore/patches/loom-skills-interleaved-rope-any-head-dim.patch
pip install gguf numpy huggingface_hub requests paramiko
cd explore
# weights-free mirror of the loom-fun packages, as ../hub (~230 MB)
python -c "
from huggingface_hub import HfApi, snapshot_download
for m in HfApi().list_models(author='loom-fun'):
    snapshot_download(m.id, local_dir='../hub/' + m.id.split('/')[1], ignore_patterns=['*.gguf'])"
python build_index.py                                       # kernel hash index of the hub
```

Layout: `loom-skills/` and `hub/` (both git-ignored) next to `explore/`. All commands below run from `explore/`.

### 1. Triage: how much is already done?

```bash
python triage.py unsloth/Qwen3-32B-GGUF                     # any GGUF repo on Hugging Face
python triage.py bartowski-Qwen2.5-0.5B-Instruct-loom       # a corpus model, judged leave-one-out
```

Prints kernel coverage, the learned corrections it would apply, any flags, and the verdict (`NO LLM` or the list of
things an LLM needs to do).

### 2. Build the package (no LLM)

```bash
python build_new.py bartowski/Qwen2.5-3B-Instruct-GGUF --quant Q4_K_M
#   --out DIR            output directory (default new_out/<repo>-loom)
#   --weights FILE.gguf  hard-link real weights into pkg/parameter/ (default: header-only stub)
#   --tokenizer FILE     full HF tokenizer.json (default: found from the GGUF's base model and verified)
```

It stops with "needs an LLM" whenever a flag fires. Otherwise it writes `new_out/<repo>-loom/pkg/` and reports how
many kernels are identical to published ones.

### 3. Serve and verify on a GPU

```bash
bash ../loom-skills/skills/loom-setup/scripts/install_loom.sh ~/loom          # hrx-loom 0.1.0
# put the real GGUF in pkg/parameter/, then:
~/loom/.venv/bin/loom-serve --device='amdgpu://?completion_spin_ns=4294967295' \
    --listen=127.0.0.1:8140 --model=new_out/<repo>-loom/pkg/model.json --workers=8 --memory_bytes=17179869184
# correctness vs llama.cpp ROCm on the same GGUF
LL=$(bash ../loom-skills/skills/loom-benchmark/scripts/fetch_llamacpp.sh)
LOOM_ROOT=~/loom LEVEL=dev LLAMACPP_DIR=$LL bash ../loom-skills/skills/loom-benchmark/scripts/gates.sh \
    new_out/<repo>-loom/pkg http://127.0.0.1:8140 path/to/model.gguf bench/
```

To run on another Linux box from Windows, `rsh.py` (SSH via paramiko; host, user and password from `$HALO_HOST`, `$HALO_USER`, `$HALO_PW`) and
`remote/run_model.sh` do the copy, weight download, serve, smoke test and gates in one go:

```bash
python rsh.py put new_out/<repo>-loom/pkg_noweights.zip /home/<user>/loom-next-test/<dir>/pkg.zip
python rsh.py put new_out/<repo>-loom/kit /home/<user>/loom-next-test/<dir>/kit
python rsh.py sh remote/run_model.sh <dir> <hf-repo> <file.gguf> 8141 dev
```

---

## Files

All code is in `explore/`.

| file | what it does |
|---|---|
| `triage.py` | the banner: coverage, learned corrections, flags, verdict |
| `build_new.py` | the no-LLM single-shot port of a new GGUF |
| `exp6_review.py` | the core: learns reviewer corrections and the novelty and implication gates |
| `exp3_signatures.py` | header-only kernel coverage (the "N% already published" number) |
| `exp4_generator.py` | leave-one-out rebuilds of the corpus (`own`, `inspect`, `sibling`, `learned` modes) |
| `loomir.py`, `build_index.py` | Loom IR parser and hasher; kernel index of the hub |
| `exp1_reuse.py`, `exp2_respecialize.py`, `holes.py`, `exp5_chat.py` | the strategies that were explored and rejected |
| `stub.py` | fast sparse GGUF header stubs (Windows NTFS) |
| `exp7_control.py` | control rebuild to separate kit drift from rule errors |
| `rsh.py`, `remote/*.sh` | run packages and gates on a remote GPU box |
| `STRATEGY.md` | the longer technical write-up |
| `patches/` | the kit fix that Llama-3.2-1B needed (interleaved RoPE for any head size that is a multiple of 64) |
| `exp6_inspect.json`, `exp*.json`, `exp4_*/results.json` | the harvested corpus data and the measured results |
