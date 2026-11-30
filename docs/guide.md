# loom-next guide

How loom-next works, how to run every command, and how the repo is maintained. For the short version, see the
[README](../README.md).

**`port` reads no published package.** Its inputs are the model's own files (GGUF and mmproj headers, tokenizer)
and the generator's (`loom_next/generator/`, `catalogs/`, `choices/`, `support.json`, `drafters.json`). It runs with
`corpus/` deleted.

**Built exactly as `port` builds them, 19 of the 25 reference models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) come out with the published kernels**, drafter for
speculative decoding included. Every other one differs only by an input the published package had and `port` doesn't:
its tuning measured on hardware (3 models) or its build settings (3). Given those back, all 25 come out with exactly
the published kernels and per-GPU presets (R9700, 16 GB gfx1201, Radeon 890M).

**Targets Loom 0.2.0** (`hrx-loom` 0.2.0), the version every loom-fun package is published for.

**About 45 s per model**, from Hugging Face repo to Loom package, on one desktop CPU. No GPU is needed and the weights
aren't downloaded.

## Overview
**Port models to Loom without an LLM, and stop when the generator can't be trusted.**

Normally, an AI agent ports each model to Loom from scratch. loom-next generates the package directly from the GGUF
header. If a new model only uses what models already validated on hardware use, it builds the package in under a
minute. If not, it stops and lists exactly what an LLM or a human needs to do.

> **Tested on the 44 reference models (25 published on loom-fun, 19 validated by loom-next):** rebuilt as `port`
> would, 32/44 have the validated kernels, and each of the other 12 differs only by an input `port` doesn't have
> (measured tuning, build settings, a vision block). With those inputs, 44/44 are identical, kernels and `model.json`
> presets. Judged as if each were new, `port` would stop for a review on 30 of them, mostly the only reference model of
> their architecture.
> [Details and limits →](evaluation.md)

## Two sets of models

loom-next talks about two groups of models. They do different jobs, so it helps to keep the names apart.

* **The reference set: the 44 models in `corpus/`.** Every one of them was run on a GPU and passed the kernel tests
  and the gates against llama.cpp: 25 published on loom-fun and 19 that loom-next validated itself. It is kept small on
  purpose: one model per architecture, plus another wherever it reaches generator code or kernels the first doesn't. The one
  exception is Inkling-2-Mini. Its compare gate ran 22 of 24 prompts, because the server refused the two longest
  documents for lack of memory on the shared test machine; its evidence in `loom_next/support.json` says so. They are
  all listed in `loom_next/support.json`. This is the set loom-next trusts, and the set to maintain. `port` builds a new model on
  its own only when everything that model needs is already in a reference model, and `evaluate` checks that every
  reference model still builds exactly as validated.
* **The target set: the 500 popular Hugging Face models loom-next aims to cover.**
  It measures coverage: how many models `port` builds with no LLM. A target model that `port` builds is **ported**,
  which means it uses only what the reference set covers. It is not proven to work on a GPU until it is run there.

A target model joins the reference set when it passes the kernel tests and gates on a GPU and is added with `record`.
That is how a new architecture becomes something `port` can build alone.

## How it works

The package generator (`loom_next/generator/`) builds a whole package, with thousands of kernels, from the model file's
header:

1. **Read the header.** loom-next downloads only the first few MB of the GGUF, not the weights. The generator's
   `inspect_gguf.py` turns it into a config: sizes, RoPE, quant formats, chat block and so on.
2. **Stop when unsure.** If the model needs something no model validated on hardware has (an architecture, a tensor
   role, a weight format, a metadata key: `loom_next/support.json`), or the generator warns that it is guessing (an
   unsupported layout, a chat template it can't reproduce), loom-next stops and prints a to-do list. A template whose
   chat it reproduces exactly but whose tool-call format it doesn't model is ported chat-only: tool calling is
   disabled (the model card says "no") and the triage names the reason.
3. **Build.** The generator's `build.py` writes the package with its own default settings (native context, KV pool,
   prefill chunk), sized for the default device's memory budget (`build_memory_gib` in the Strix Halo's
   `device.json`, not the build machine's RAM). The image input comes from the model's mmproj header
   (`vision/add_vision.py`). The drafter for speculative decoding is the one measured on hardware for the GGUF repo
   (`loom_next/drafters.json`), else build.py's default. When `corpus/` is there, `port` also reports how many
   kernels match a validated package.
4. **Add the per-GPU presets.** `presets.py` adds a `model.json` preset for each GPU that needs settings beyond the
   default ones (`chat-r9700`, `chat-16gb`, `chat-gfx1150`). The R9700's is computed from the package's own memory
   sizing; the 16 GB class and the Radeon 890M take the context measured on those GPUs
   (`loom_next/choices/device/<family>/<device>/results.json`), so a model never measured there gets none.
5. **Record the Quick start.** `info.json` records, for each GPU the package serves on, the `quick_start` its card's
   Quick start prints: the preset, the `--device` URI and the other `loom-serve` flags (the ones measured for the
   model in the GPU's `results.json`, else the GPU's `serve_args` from its `device.json` plus
   `--parameter_mode=preload` where the weights fit). Launchers such as
   [Lemonade](https://github.com/lemonade-sdk/lemonade) start `loom-serve` with exactly these. A GPU the package
   doesn't fit is recorded `unsupported`. A GPU with neither a fit rule nor a measurement for the model is left out.

When a new model needs something the generator doesn't do yet, the fix goes into the generator (code only one
architecture needs is gated on its kit, `KIT == "<kit>"`, see `generator/kits.py`) or the choices in
`loom_next/choices/`, and `evaluate --use all` checks that every model of the reference set (the published ones and
the ports loom-next validated itself) still comes out identical.

Example triage output:

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already validated, 21% re-specialized by the generator, 0% new
config  : inspect_gguf.py (kit none)
chat    : derived from the template, every probe OK or unsupported by it
verdict : NO LLM - build, then the golden/e2e check (every kernel has a validated twin)
```

## How to run

### Setup

```bash
pip install git+https://github.com/loom-fun/loom-next
```

This installs the `loom-next` command, enough for `triage` and `port` from any folder. `evaluate`, `record` and
`support --refresh` read `corpus/`, so run those from a clone installed with `pip install -e .` (or as
`python -m loom_next` from the repo root, without installing).

### Check a model (no build)

```bash
loom-next triage unsloth/Qwen3-32B-GGUF
```

This shows how much is already done and whether an LLM is needed. It is optional: `port` runs the same checks and
stops before building, but `triage` adds the kernel breakdown and the chat-template probes, and takes several models at
once.

### Port a model

```bash
loom-next port bartowski/Qwen2.5-3B-Instruct-GGUF
```

The package is written to `out/<repo>-loom`. Options:

* `--quant Q` picks the GGUF quant. The default is Q4_K_M, or the quant `loom_next/drafters.json` measured the repo
  with.
* `--out DIR` sets the output folder.
* `--weights FILE.gguf` adds the real weights. Without it, the package contains a header-only placeholder.
* `--tokenizer FILE` uses a specific `tokenizer.json`. By default it is generated from the GGUF's own vocabulary with
  llama.cpp's tokenization rules (`loom_next/gguf_tokenizer.py`), and checked against the base model's `tokenizer.json`
  on Hugging Face. When the two disagree, `port` prints a warning and keeps one: the Hugging Face file when the
  disagreement can come from what the GGUF does not record (no `tokenizer.ggml.pre`, no
  `tokenizer.ggml.add_space_prefix`, or a normalizer), the GGUF's otherwise.
* `--unvalidated` builds even when `port` would stop. Use it only to validate a new architecture on hardware (below).

A model whose GGUF repo has an entry in `loom_next/drafters.json` is built with the drafter measured for it: a DFlash
drafter or a Gemma 4 assistant from another repo (only its header is read; `port` prints where the real file is), or
the GGUF's own MTP block, at the measured depth. Any other model gets build.py's default: its MTP block if the GGUF has
one, else no speculative decoding. `loom-next drafters` lists the entries; `drafters --import-corpus`
re-reads them from the loom-fun packages in `corpus/`.

### Add an architecture

`port` stops for a kernel that no model in `loom_next/support.json` has, because only those were validated on
hardware: the loom-fun packages, and the models loom-next validated itself. Once the generator supports a new
architecture, validate one or more of its models with the real weights and record them:

```bash
loom-next port unsloth/LFM2-1.2B-GGUF --weights LFM2-1.2B-Q4_K_M.gguf --unvalidated --out work
# on the GPU: the kernel unit tests (make_kernel_tests.py + run_kernel_tests.sh) and the loom-benchmark gates vs llama.cpp
loom-next record work --kernel-tests ktest.log --gates gates.log
```

`record` refuses unless every kernel test passed and the gates report `GATES PASS`. It adds the model to
`loom_next/support.json`, the one list of validated models, with its requirement units and the evidence, and saves its
header dumps and its package's kernels in `corpus/headers/<slug>/`. From then on, `port` builds other models of the
architecture without stopping, and `evaluate` rebuilds it with the published models. `loom-next support`
lists the validated models; `support --refresh` recomputes their units from `corpus/headers/` and the published
models' expected kernels from their packages on Hugging Face, at the revision each entry pins (after moving a model to
a newer revision).

### Serve a package

Packages need Loom 0.2.0. Put the real GGUF in `pkg/parameter/` (or pass `--weights` to `port`), and the drafter's
GGUF if it has one, then on Linux or Windows:

```bash
pip install "hrx-loom[hf]==0.2.0"
loom-serve --model=pkg '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

These are the Strix Halo flags the loom-fun model cards use. `port` prints each GPU's flags, and `pkg/info.json`
records them (`devices.<gpu>.quick_start`).

### Port and serve in one step

```bash
loom-next serve bartowski/Qwen2.5-0.5B-Instruct-GGUF        # or: loom-next serve -hf ORG/REPO[:QUANT]
```

`serve` works like `llama-server -hf ORG/REPO[:QUANT]`, in four steps:

1. **Port.** It runs `port` at the repo's current commit. It never fetches a published package. The package is cached in
   `~/.cache/loom-next/serve/`, keyed by commit, quant and generator version, so the next run skips this step. If
   `port` stops, `serve` stops too, lists what is missing, and suggests `loom-next triage` or llama.cpp.
2. **Weights.** It reuses the GGUF, mmproj and drafter files already in the Hugging Face cache, and downloads only the
   missing ones. It checks that the GPU's settings exist, that `loom-serve` is installed, and that there is enough free
   disk space before downloading anything.
3. **Start.** It runs `loom-serve` with the `quick_start` that `pkg/info.json` records for the Strix Halo. The GPU isn't
   detected: pass `--gpu` (for example `--gpu radeon-r9700`) to use another GPU's settings.
4. **Ready.** It waits until `/v1/models` lists the model, then prints the URL. Ctrl+C or SIGTERM stops `loom-serve`.

Options: `--host` and `--port` (default `127.0.0.1:8080`), `--revision`, `--gpu`, `--loom-serve PATH` (or
`LOOM_SERVE`), `--hf-token`, `--offline` (only packages ported before and cached weights), `--rebuild`, and
`--timeout`. Arguments after `--` go to `loom-serve` as they are. llama-server flags that mean nothing to Loom (`-ngl`,
`-fa`, `-c`, `-np`, `--jinja`, ...) are accepted and ignored, so llama.cpp command lines still work.

### Port from GitHub Actions

```bash
gh workflow run port.yml -f checkpoint=bartowski/Qwen2.5-3B-Instruct-GGUF -f quant=Q4_K_M
```

You can also start it from the repo's *Actions* tab. The run uploads the package (without weights) and a report. If
the model needs a review, the run fails and the report explains why.

### Measure the loom-draft cards on DevLab

`devlab-bench.yml` runs every 15 minutes. It finds the
[loom-draft](https://huggingface.co/loom-draft) cards whose current programs have no Strix Halo (gfx1151) performance
yet, the reference set first, then the target set. It starts `devlab-bench-model.yml` for up to 10 of them, each on its
own DevLab Strix Halo runner. That run measures Loom and llama.cpp on the same machine with loom-skills'
`devlab_perf.sh`, adds the numbers to the card with loom-skills' card tools, and uploads the card. No LLM is involved.
No new run starts while 20 runs are queued or running, so it never takes more than 20 DevLab machines.

A card is not started again while its run is queued or running, or after a run's measurement (its `bench` job) failed
on the same programs. When a card is uploaded with new programs, it is measured again. A cancelled run doesn't count as
a failure, so it is retried. Neither does a run that measured the card but failed to publish it (its `publish` job): the
card is measured once more, in case the upload was fixed since, and skipped only if that run fails to publish too.
`gh workflow run devlab-bench.yml -f dry_run=true` lists what would start.

### Refresh the target set and loom-draft

The target set (`loom_next/targets.json`) is the top 500 chat LLMs from loom-skills' `rank_models.py`, one entry per
model. `.github/scripts/targets_refresh.py` drops duplicates (the same Q4_K_M repo, model name or file) and models that
don't write chat replies (classifiers, decision models, non-causal models), and keeps the first 500 that pass:

```bash
python rank_models.py --top 800 --max-gb 80 --pages 13 --trending-pages 4 -o ranked.json   # loom-skills skills/loom-fleet/scripts
python .github/scripts/targets_refresh.py check ranked.json -o checked.json
python .github/scripts/targets_refresh.py build ranked.json checked.json                   # writes loom_next/targets.json
```

loom-draft holds the target set's models that port (`report_coverage.py`'s result), tagged `loom-target-set`, and the
reference set, tagged `loom-reference-set`. `.github/scripts/draft_publish.py` keeps it that way: `plan` lists the repos
to create, delete and retag, `build` ports and compares each package with the live repo, and `push` uploads the new ones
and those whose programs changed (other differences would replace a card's measurements without a new bench).

```bash
python .github/scripts/draft_publish.py plan --coverage coverage.json
python .github/scripts/draft_publish.py build && python .github/scripts/draft_publish.py push --states new,programs
python .github/scripts/draft_publish.py delete --yes && python .github/scripts/draft_publish.py retag
```

`.github/workflows/draft-sync.yml` runs these steps after every merge to main that touches `loom_next/`, `corpus/` or
the scripts, on a DevLab Strix Halo runner and with no LLM. A target that gets no verdict in a run (a timeout, a download
error) keeps its repo. A plan that would delete more than 20 repos is refused; run the workflow by hand with a higher
`max_delete` once the coverage is right. Use `dry_run` to see the plan and build states without changing loom-draft.

### Open issues for new trending models

`trending.yml` runs every night. It opens an issue (label `new-model`) for each chat LLM in the top 20 of the Hugging
Face trending list that loom-next doesn't support yet, at most once per model. A model gets an issue only if it meets
the target set's criteria, leaving out the popularity rank: `rank_models.py`'s name exclusions, LLM pipelines and
provenance, a plain Q4_K_M of at most `max_gb` (80 GB) in the same repo order, and `targets_refresh.py check`'s
exclusions on that GGUF. A model that fails gets no issue and is checked again the next night, so it is picked up once
a Q4_K_M that fits is uploaded. `gh workflow run trending.yml -f dry_run=true` lists the issues and the skipped models.

### Build an issue with Claude Code

Adding the `clearance-to-build` label to an issue starts `build-issue.yml` on a DevLab Strix Halo runner. Claude Code
works on the issue unattended, following `.github/claude/build-issue.md`. That file gives it the issue and its comments,
the rules for growing the repo (support the unit, not the model; claim only what passed the kernel tests and gates on
the GPU; keep `pytest` green), and a hard stop 3h50 after the workflow started. The workflow then pushes
`claude/issue-N-RUN` and opens a PR. The PR is ready when Claude reports the issue complete, and a draft when the work
is partial or ran out of time. If Claude declines (nothing committed, because the model can't be supported reusably),
the workflow posts its reasons and closes the issue as not planned. A closed issue keeps `trending_issues.py` from opening
the model again. The workflow comments on the issue as soon as it is triggered, before a DevLab runner is free. The
label is removed at the end, so adding it again starts over. `gh workflow run build-issue.yml -f issue=N` does the same.

Claude Code signs in by workload identity federation: the job's GitHub OIDC token is exchanged for a short-lived
Anthropic token, with no API key stored. The federation rule in the Claude Console has to accept this repository's
`issues` events (subject `repo:loom-fun/loom-next:ref:refs/heads/main`, audience `https://api.anthropic.com`). Claude
gets no GitHub credentials; the workflow pushes after it exits. A PR opened with the workflow's own token doesn't start
`gates.yml`; set a `LOOM_BOT_TOKEN` secret (a bot or app token) for one that does. The repository variable
`CLAUDE_MODEL` picks the model.

### The report page

`docs/index.html` presents the [report](https://improved-fortnight-5yrqgm6.pages.github.io/) with numbers that `report.yml` re-checks every 6 hours (or with
`gh workflow run report.yml`). It runs `evaluate` on a GitHub runner, `port` on every model of the target set
(`loom_next/targets.json`) on a DevLab Strix Halo runner, 10 at a time, and reads the loom-draft and loom-fun cards on
Hugging Face. `docs/build_data.py` then writes `docs/assets/report-data.js` and commits it. If a job fails, its
section keeps the previous values, and the page marks them as stale. The site is served by GitHub Pages from `main`,
folder `/docs`, which has to be enabled once in the repo settings.

### Reproduce the evaluation

```bash
loom-next evaluate              # each model built exactly as port would build it
loom-next evaluate --use all    # with every validated input: the regression check, 44/44
```

Both rebuild the reference set, every model of `loom_next/support.json`: the 25 published ones and the 19 ports
loom-next validated on hardware. They read only `corpus/` and download nothing.

Each takes about 30 s on a 32-thread CPU. `--use tuning,build,...` gives back only some of the published
inputs. See [evaluation.md](evaluation.md).

## What's in the repo

| path | what it is |
|---|---|
| `loom_next/cli.py` | the commands: `triage`, `port`, `evaluate`, `record`, `support`, `drafters` |
| `loom_next/triage.py`, `port.py`, `evaluate.py`, `record.py` | one module per command; `triage.stops` decides when `port` stops |
| `loom_next/coverage.py`, `support.py`, `support.json` | the "N% already validated" estimate, the kernels no validated model has, and the one list of validated models (loom-fun's and loom-next's: units, build settings, files, evidence) that `port` and `evaluate` both read |
| `loom_next/drafters.py`, `drafters.json` | the drafter measured on hardware for each GGUF repo (imported from the loom-fun packages) |
| `loom_next/workspace.py` | runs the generator in place on header stubs in a work directory |
| `loom_next/corpus.py`, `gguf_header.py`, `hf.py`, `loom_ir.py` | reading the corpus (for `evaluate`), GGUF headers, Hugging Face repos and `.loom` kernels |
| `loom_next/generator/` | the package generator: header to config (`inspect_gguf.py`), config to package (`build.py`), per-GPU presets and Quick starts (`presets.py`); per-architecture code gated on the kits of `kits.py` (`flint`, `gemma4`, `glimmer`, `gpt-oss`, `inkling2`, `lfm2moe`) |
| `loom_next/catalogs/` | hand-written catalog packages served instead of generated programs (`qwen4exp`) |
| `loom_next/choices/` | the build choices per architecture, device and model that the generator resolves, and the devices (memory, build budget, preset source, measured results) |
| `corpus/` | the reference set, the test payload of `evaluate` and not an input of `port`: every reference model's header dumps, validated config, tokenizer and expected kernels and presets (`headers/<slug>/`); a published model's expected kernels come from its package on Hugging Face, at the revision `support.json` pins |

The generator and choices started as a copy of [loom-skills](https://github.com/loom-fun/loom-skills) at tag
`sdk0.2.0-u5` (commit `33c407da`, MIT, see `LICENSE-loom-skills` and `THIRD_PARTY_NOTICES.md`). loom-next doesn't depend
on loom-skills; all changes are made here.
