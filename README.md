# loom-reuse: port models to Loom by reusing what loom-fun already published

**Converted 45/51 models with no LLM in the loop.** Each of the 51 models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was hidden from the corpus in turn and rebuilt using only
the other 50. In 45 cases the result was byte-identical to the package the normal, LLM-reviewed porting flow produced.
Of the other 6, 5 were flagged as "needs an LLM" *before* building, so they were never silently wrong.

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

## Results: leave-one-out over the loom-fun corpus (51 models)

Each model is judged with its own package hidden: its rules come only from the other 50.

| measurement | result |
|---|---|
| rebuild from each model's own reviewed config (control: is the kit deterministic?) | 50/51 byte-identical |
| rebuild from header + rules learned from the *other* 50 models | **45/51 identical to the control** |
| of the 6 misses, flagged before building | 5 |
| the 6th miss | a speed knob: correct output, different kernels |
| learned rules that were wrong when applied | 0 |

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
cd explore
# weights-free mirror of the loom-fun packages, as ../hub (~230 MB)
python -c "
from huggingface_hub import HfApi, snapshot_download
for m in HfApi().list_models(author='loom-fun'):
    snapshot_download(m.id, local_dir='../hub/' + m.id.split('/')[1], ignore_patterns=['*.gguf'])"
python build_index.py                                       # kernel hash index of the hub
```

Layout: `loom-skills/` and `hub/` (both git-ignored) next to `explore/`. All commands below run from `explore/`.

### Reproduce 45/51

```bash
python exp6_review.py                        # the review rules, learned leave-one-out; prints what they predict
python exp4_generator.py --modes own,inspect,sibling,learned --out exp4_all   # rebuild all 51 models (CPU only)
python exp4_summary.py exp4_all/results.json
```

The last lines of the summary are the table above:

```
own      identical 50 of 51
inspect  identical 20 of 51   reproduces the control 20 of 51
sibling  identical 25 of 51   reproduces the control 25 of 51
learned  identical 44 of 51   reproduces the control 45 of 51
```

The extra model under "reproduces the control" is Qwen3-4B-Instruct-2507. Its published package predates a kit
change, so even its own reviewed config no longer rebuilds it byte-for-byte; the learned build equals that control.
`exp4_generator.py` also takes `--slugs A,B` to rebuild only some models and `--jobs N`.

### Triage one model

```bash
python triage.py bartowski-Qwen2.5-0.5B-Instruct-loom       # a corpus model, judged leave-one-out
```

Prints kernel coverage, the learned corrections it would apply, any flags, and the verdict (`NO LLM` or the list of
things an LLM needs to do).

---

## Files

All code is in `explore/`.

| file | what it does |
|---|---|
| `exp6_review.py` | the core: learns reviewer corrections and the novelty and implication gates |
| `exp4_generator.py`, `exp4_summary.py` | leave-one-out rebuilds of the corpus (`own`, `inspect`, `sibling`, `learned` modes) and their summary |
| `triage.py` | the banner: coverage, learned corrections, flags, verdict |
| `exp3_signatures.py` | header-only kernel coverage (the "N% already published" number) |
| `loomir.py`, `build_index.py` | Loom IR parser and hasher; kernel index of the hub |
| `exp1_reuse.py`, `exp2_respecialize.py`, `holes.py`, `exp5_chat.py` | the strategies that were explored and rejected |
| `exp7_control.py` | control rebuild to separate kit drift from rule errors |
| `stub.py` | fast sparse GGUF header stubs (Windows NTFS) |
| `exp6_inspect.json`, `exp*.json`, `exp4_*/results.json` | the harvested corpus data and the measured results |
| `STRATEGY.md` | the longer technical write-up |
