# loom-next: port models to Loom by reusing what loom-fun already published

**Converted 45/51 models with no LLM in the loop.** Each of the 51 models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was hidden from the corpus in turn and rebuilt using only
the other 50. In 45 cases the result was byte-identical to the package the normal, LLM-reviewed porting flow produced.
All 6 others were flagged as "needs an LLM" *before* building, so none was silently wrong.

Instead of porting each model from scratch with an LLM, this tool starts by saying how much is already done:

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already published, 21% re-specialized by the kit, 0% new
config  : kit starter inspect_gguf.py + 0 learned review rule(s) []
verdict : NO LLM - build with the kit, then the golden/e2e check (all kernels have published twins)
```

When nothing is new, it builds the package without calling an LLM at all. When something is new, the LLM gets a short,
precise to-do list instead of a whole port.

---

## How it works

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
2. **Apply learned corrections.** From the published models it learns rules such as "for architecture X, reviewers
   always set key K to value V". A rule is kept only if at least 2 models support it, they all agree, and a reviewer
   actually changed that key. Chat-template fixes are learned the same way.
3. **Refuse to guess on anything new.** Two safety gates stop the tool from copying a rule onto a model it doesn't fit:
   * *Novelty gate:* if the model has a header key none of the rule's source models had, the tool flags it instead of
     applying the rule.
   * *Implication gate:* if 80%+ of models with header key H needed a correction K, a model with H but no K is
     flagged.

   The kit's own `WARNING` and `chat FAIL` lines also count as flags.
4. **Build with the kit.** The kit generates the package from the corrected config. No LLM is involved.
5. **Check against the published kernels.** Every generated kernel is hashed and compared with the published ones.
   A kernel that matches a published, GPU-validated one inherits that trust.

If any flag fires, the tool stops and prints exactly what an LLM (or a human) needs to look at.

### Why this approach

Other ways of reusing the hub were measured before settling on this one (their code is not kept here):

| idea | result |
|---|---|
| Splice published kernel text into new models | 83% of kernels already exist byte-for-byte, but sizes are baked into them, so splicing doesn't produce a new package |
| Learn each kernel's numbers as formulas of the config | +1%; the numbers come from generator logic, not from simple formulas |
| Copy the closest sibling's config | only 25/51 correct; too coarse |
| Rerun the kit on the raw header with no corrections | only 20/51 correct; the reviewer's corrections matter |
| **Header + learned review corrections + gates (this repo)** | **45/51 correct, the other 6 flagged in advance, 0 wrong rules applied** |

---

## Results: leave-one-out over the loom-fun corpus (51 models)

Each model is judged with its own package hidden: its rules come only from the other 50.

| measurement | result |
|---|---|
| rebuild from each model's own reviewed config (control: is the kit deterministic?) | 50/51 byte-identical |
| rebuild from header + rules learned from the *other* 50 models | **45/51 identical to the control** |
| of the 6 misses, flagged before building | 6/6 |
| silently wrong packages (differ from the control with no flag) | 0 |
| reproduced *and* passed every gate, so the tool never stopped for a review | 30/51 |

Of the 45, 44 are byte-identical to the published package. The 45th, Qwen3-4B-Instruct-2507, predates a kit change:
even its own reviewed config no longer rebuilds it byte-for-byte, and the learned build equals that control.

The gates are conservative. For 15 of the 45 they asked for a review that turned out to be unnecessary:
* 9 tripped a starter-kit warning that the architecture's own example kit already handles ("arch unknown to the
  starter: rope_type is a guess", "head_dim 512").
* 8 are the only published model of their architecture, so with it held out the architecture itself counts as a new op.

(2 models are in both groups.) A false alarm costs one review; a silent miss would cost a broken package. The misses
themselves were the Qwen vision models' `mrope`, a new architecture (Flint), a model with no derivable chat block
(Muse-Glimmer) and a speed knob (`rdna4_f16_ffn` on gemma-4-E2B).

### How fast it is

No LLM calls means a port is bounded by the kit's CPU-side generator, not by an agent session. Measured on one desktop
(32-thread CPU, Windows), no GPU involved.

**One new model: ~45 s from Hugging Face repo to Loom package.** That is the whole `port` command: it reads the GGUF
header over HTTP (no weights downloaded), applies the learned review, builds with the kit (~15 s of it) and compares
every kernel with the 51 published packages. The GitHub workflow takes about the same.

**Optional preview:** `triage` alone, without building, takes ~17 s for a Hugging Face repo (~12 s for a published
model). `port` doesn't need it.

**The whole 45/51 evaluation: ~4 min (239 s).** It runs 102 builds (each of the 51 models rebuilt twice, control and
learned) with no HTTP or triage, 30 at a time. Sharing the CPU slows each build from ~15 s to a median of 39 s
(23 s to 138 s; the slowest are Gemma 4 and Nemotron, which have the most kernels). Batching is why the total works out
to under 5 s per model, even though no single model is that fast.

### Limits

* 45/51 measures *reproducing what the reviewed flow produced* (byte-identical programs), not a new hardware run for
  each of the 45. Identical programs inherit the published packages' validation.
* Each model's reviewed config is hidden, but the kit's code is not. About 6 of the 45 are the only published model
  of their architecture, so the kit already carries code written while porting them. Counting only architectures
  with at least two published models gives roughly 39.
* 51 models is a small corpus. Rule support is thin, and precision should be re-measured as the hub grows.
* The results are for the kit at `loom-skills` commit `8467b588` and `hrx-loom` 0.1.0, the version loom-fun's models
  target.

---

## How to run

### Setup

```bash
git clone https://github.com/danielholanda/loom-next && cd loom-next
# the kit + fleet header dumps, at the commit these results were measured on
git clone https://github.com/loom-fun/loom-skills
git -C loom-skills checkout 8467b588de4a94d9e97b7fe4f5f9d650ed8de28f
pip install gguf numpy huggingface_hub requests
cd loom_next
```

The repo already contains `hub/`, the 51 loom-fun packages without their weights (programs, configs, model cards),
and `loom_next/corpus.json`, the harvested review data. All commands run from `loom_next/`.

### Reproduce 45/51

```bash
python loom_next.py evaluate            # rebuilds all 51 models twice (control + learned), CPU only
```

It ends with:

```
control (own reviewed config) identical to published: 50/51
learned review, no LLM: identical to published 44/51, reproduces the control 45/51; of the rest, flagged before building 6/6
reproduced but flagged anyway (port would have stopped for a review): 15
time: 51 models x 2 builds in 239 s wall clock (30 jobs); learned build per model median 39 s, min 23 s, max 138 s
```

It takes about 4 minutes on a 32-thread CPU.

`--slugs A,B` rebuilds only some models, `--jobs N` sets the parallelism. Per-model results go to
`evaluate_out/evaluate.json`.

### Triage a model

```bash
python loom_next.py triage bartowski-Qwen2.5-0.5B-Instruct-loom    # a published model, judged leave-one-out
python loom_next.py triage unsloth/Qwen3-32B-GGUF                   # any GGUF repo on Hugging Face
```

Prints kernel coverage, the learned corrections it would apply, any flags, and the verdict (`NO LLM` or the list of
things an LLM needs to do). For a published model it also prints how the prediction compares with the real
reviewed config.

### Port a model

```bash
python loom_next.py port bartowski/Qwen2.5-3B-Instruct-GGUF --quant Q4_K_M
#   --out DIR            output directory (default out/<repo>-loom)
#   --weights FILE.gguf  hard-link the real weights into pkg/parameter/ (default: header-only stub)
#   --tokenizer FILE     full HF tokenizer.json (default: found from the GGUF's base model and verified)
```

It stops with "needs an LLM" whenever a flag fires; otherwise it writes the package and reports how many of its
kernels are identical to published ones.

### Port from GitHub Actions

The **Port a model to Loom** workflow (`.github/workflows/port.yml`) runs the same `triage` + `port` on a GitHub
runner. Start it from the repo's *Actions* tab ("Run workflow"), or from the command line:

```bash
gh workflow run port.yml -f checkpoint=bartowski/Qwen2.5-3B-Instruct-GGUF -f quant=Q4_K_M
```

| input | meaning |
|---|---|
| `checkpoint` | the Hugging Face GGUF repo |
| `quant` | which GGUF file to port, as a substring of its name (default `Q4_K_M`) |
| `tokenizer_repo` | optional repo holding the full `tokenizer.json` (default: found from the GGUF's base model) |

Each run saves its assets on the run page:

* `loom-package-<repo>-<quant>`: the Loom package, ready to serve once the real GGUF is copied into its
  `parameter/` folder. The weights aren't included.
* `report-<repo>-<quant>`: the triage banner, the port log, and the draft and reviewed configs.

The run summary shows the triage and the port output. A model that needs an LLM review fails the run at the port
step and uploads only the report, with the flags explaining why. A model that ports cleanly takes about a minute.

### Refresh the corpus

```bash
python loom_next.py corpus              # re-run inspect_gguf.py on every published header (after a kit update)
```

---

## Files

| path | what it is |
|---|---|
| `loom_next/loom_next.py` | the command line: `triage`, `port`, `evaluate`, `corpus` |
| `loom_next/review_rules.py` | learning the reviewer: correction rules, chat rules, novelty and implication gates |
| `loom_next/coverage.py` | header-only kernel coverage (the "N% already published" number) |
| `loom_next/kit.py` | the kit, GGUF header stubs, Loom IR kernel hashes |
| `loom_next/corpus.json` | per published model: architecture, `inspect_gguf.py` output, reviewed `llm_config.json` |
| `hub/` | the 51 published loom-fun packages, weights excluded |
| `.github/workflows/port.yml` | manually dispatched workflow: port a Hugging Face GGUF, save the package as an artifact |
