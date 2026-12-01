# loom-port guide

How loom-port works, how to run every command, and how the repo is maintained. For the short version, see the
[README](../README.md).

**`port` reads no published package.** Its inputs are the model's own files (GGUF and mmproj headers, tokenizer)
and the generator's (`loom_port/generator/`, `catalogs/`, `choices/`, `support.json`, `drafters.json`). It runs with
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

Normally, an AI agent ports each model to Loom from scratch. loom-port generates the package directly from the GGUF
header. If a new model only uses what models already validated on hardware use, it builds the package in under a
minute. If not, it stops and lists exactly what an LLM or a human needs to do.

> **Tested on the 44 reference models (25 published on loom-fun, 19 validated by loom-port):** rebuilt as `port`
> would, 32/44 have the validated kernels, and each of the other 12 differs only by an input `port` doesn't have
> (measured tuning, build settings, a vision block). With those inputs, 44/44 are identical, kernels and `model.json`
> presets. Judged as if each were new, `port` would stop for a review on 30 of them, mostly the only reference model of
> their architecture.
> [Details and limits →](evaluation.md)

## Two sets of models

loom-port talks about two groups of models. They do different jobs, so it helps to keep the names apart.

* **The reference set: the 44 models in `corpus/`.** Every one of them was run on a GPU and passed the kernel tests
  and the gates against llama.cpp: 25 published on loom-fun and 19 that loom-port validated itself. It is kept small on
  purpose: one model per architecture, plus another wherever it reaches generator code or kernels the first doesn't. The one
  exception is Inkling-2-Mini. Its compare gate ran 22 of 24 prompts, because the server refused the two longest
  documents for lack of memory on the shared test machine; its evidence in `loom_port/support.json` says so. They are
  all listed in `loom_port/support.json`. This is the set loom-port trusts, and the set to maintain. `port` builds a new model on
  its own only when everything that model needs is already in a reference model, and `evaluate` checks that every
  reference model still builds exactly as validated.
* **The target set: the 500 popular Hugging Face models loom-port aims to cover.**
  It measures coverage: how many models `port` builds with no LLM. A target model that `port` builds is **ported**,
  which means it uses only what the reference set covers. It is not proven to work on a GPU until it is run there.

A target model joins the reference set when it passes the kernel tests and gates on a GPU and is added with `record`.
That is how a new architecture becomes something `port` can build alone.

## How it works

The package generator (`loom_port/generator/`) builds a whole package, with thousands of kernels, from the model file's
header:

1. **Read the header.** loom-port downloads only the first few MB of the GGUF, not the weights. The generator's
   `inspect_gguf.py` turns it into a config: sizes, RoPE, quant formats, chat block and so on.
2. **Stop when unsure.** If the model needs something no model validated on hardware has (an architecture, a tensor
   role, a weight format, a metadata key: `loom_port/support.json`), or the generator warns that it is guessing (an
   unsupported layout, a chat template it can't reproduce), loom-port stops and prints a to-do list. A template whose
   chat it reproduces exactly but whose tool-call format it doesn't model is ported chat-only: tool calling is
   disabled (the model card says "no") and the triage names the reason.
3. **Build.** The generator's `build.py` writes the package with its own default settings (native context, KV pool,
   prefill chunk), sized for the default device's memory budget (`build_memory_gib` in the Strix Halo's
   `device.json`, not the build machine's RAM). The image input comes from the model's mmproj header
   (`vision/add_vision.py`). The drafter for speculative decoding is the one measured on hardware for the GGUF repo
   (`loom_port/drafters.json`), else build.py's default. When `corpus/` is there, `port` also reports how many
   kernels match a validated package.
4. **Add the per-GPU presets.** `presets.py` adds a `model.json` preset for each GPU that needs settings beyond the
   default ones (`chat-r9700`, `chat-16gb`, `chat-gfx1150`). The R9700's is computed from the package's own memory
   sizing; the 16 GB class and the Radeon 890M take the context measured on those GPUs
   (`loom_port/choices/device/<family>/<device>/results.json`), so a model never measured there gets none.
5. **Record the Quick start.** `info.json` records, for each GPU the package serves on, the `quick_start` its card's
   Quick start prints: the preset, the `--device` URI and the other `loom-serve` flags (the ones measured for the
   model in the GPU's `results.json`, else the GPU's `serve_args` from its `device.json` plus
   `--parameter_mode=preload` where the weights fit). Launchers such as
   [Lemonade](https://github.com/lemonade-sdk/lemonade) start `loom-serve` with exactly these. A GPU the package
   doesn't fit is recorded `unsupported`. A GPU with neither a fit rule nor a measurement for the model is left out.

When a new model needs something the generator doesn't do yet, the fix goes into the generator (code only one
architecture needs is gated on its kit, `KIT == "<kit>"`, see `generator/kits.py`) or the choices in
`loom_port/choices/`, and `evaluate --use all` checks that every model of the reference set (the published ones and
the ports loom-port validated itself) still comes out identical.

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
pip install git+https://github.com/loom-fun/loom-port
```

This installs the `loom-port` command, enough for `triage` and `port` from any folder, and on Linux and Windows x86_64
also Loom 0.2.0 to serve the packages (`hrx-loom` has no wheels for other platforms). `evaluate`, `record` and
`support --refresh` read `corpus/`, so run those from a clone installed with `pip install -e .` (or as
`python -m loom_port` from the repo root, without installing).

### Check a model (no build)

```bash
loom-port triage unsloth/Qwen3-32B-GGUF
```

This shows how much is already done and whether an LLM is needed. It is optional: `port` runs the same checks and
stops before building, but `triage` adds the kernel breakdown and the chat-template probes, and takes several models at
once.

### Port a model

```bash
loom-port bartowski/Qwen2.5-3B-Instruct-GGUF
```

This is the `port` command (`loom-port port ORG/REPO` is the same). The package is written to `out/<repo>-loom/pkg`,
and `port` ends with the one command that serves it (see [Serve a package](#serve-a-package)). Options:

* `--quant Q` picks the GGUF quant. The default is Q4_K_M, or the quant `loom_port/drafters.json` measured the repo
  with.
* `--out DIR` sets the output folder.
* `--weights FILE.gguf` puts the real GGUF in `pkg/parameter/`, instead of a header-only placeholder. A model with no
  drafter and no vision projector then serves from `pkg/` directly, and the command `port` prints is `loom-serve` alone.
* `--gpu GPU` prints the serve command for another GPU (a key or alias of `loom_port/choices/device/`, for example
  `radeon-r9700`). The default is the Strix Halo.
* `--tokenizer FILE` uses a specific `tokenizer.json`. By default it is generated from the GGUF's own vocabulary with
  llama.cpp's tokenization rules (`loom_port/gguf_tokenizer.py`), and checked against the base model's `tokenizer.json`
  on Hugging Face. When the two disagree, `port` prints a warning and keeps one: the Hugging Face file when the
  disagreement can come from what the GGUF does not record (no `tokenizer.ggml.pre`, no
  `tokenizer.ggml.add_space_prefix`, or a normalizer), the GGUF's otherwise.
* `--unvalidated` builds even when `port` would stop. Use it only to validate a new architecture on hardware (below).

A model whose GGUF repo has an entry in `loom_port/drafters.json` is built with the drafter measured for it: a DFlash
drafter or a Gemma 4 assistant from another repo (only its header is read; `loom-fetch` gets the real file), or
the GGUF's own MTP block, at the measured depth. Any other model gets build.py's default: its MTP block if the GGUF has
one, else no speculative decoding. `loom-port drafters` lists the entries; `drafters --import-corpus`
re-reads them from the loom-fun packages in `corpus/`.

### Add an architecture

`port` stops for a kernel that no model in `loom_port/support.json` has, because only those were validated on
hardware: the loom-fun packages, and the models loom-port validated itself. Once the generator supports a new
architecture, validate one or more of its models with the real weights and record them:

```bash
loom-port unsloth/LFM2-1.2B-GGUF --weights LFM2-1.2B-Q4_K_M.gguf --unvalidated --out work
# on the GPU: the kernel unit tests (make_kernel_tests.py + run_kernel_tests.sh) and the loom-benchmark gates vs llama.cpp
loom-port record work --kernel-tests ktest.log --gates gates.log
```

`record` refuses unless every kernel test passed and the gates report `GATES PASS`. It adds the model to
`loom_port/support.json`, the one list of validated models, with its requirement units and the evidence, and saves its
header dumps and its package's kernels in `corpus/headers/<slug>/`. From then on, `port` builds other models of the
architecture without stopping, and `evaluate` rebuilds it with the published models. `loom-port support`
lists the validated models; `support --refresh` recomputes their units from `corpus/headers/` and the published
models' expected kernels from their packages on Hugging Face, at the revision each entry pins (after moving a model to
a newer revision).

### Serve a package

Packages need Loom 0.2.0 (installed with loom-port on Linux and Windows x86_64, or
`pip install "hrx-loom[hf]==0.2.0"`). `port` records where every
parameter file comes from in `pkg/model.json` (`origins`: the GGUF repo, and the drafter's repo if it has one, each at
the commit `port` read) and writes the `pkg/model.json.lock` that `loom-fetch` checks the files against. It then prints
one command:

```bash
loom-fetch out/<repo>-loom/pkg/model.json --preset=chat --output=out/<repo>-loom/serve && \
  loom-serve --model=out/<repo>-loom/serve '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=fixed --parameter_mode=preload
```

`loom-fetch` installs the package into `out/<repo>-loom/serve` (it does not install into `pkg/` itself). The weights
come from the Hugging Face cache, and the missing ones are downloaded into it, so running the command again takes a
second. On Windows, `port` wraps the pair in `cmd /c "loom-fetch ... && loom-serve ..."`, so the line works in cmd.exe,
Windows PowerShell 5.1 (which has no `&&`) and PowerShell 7. Paths under the current directory are printed relative to
it.

The `loom-serve` flags are the Strix Halo ones the loom-fun model cards use. `pkg/info.json` records each GPU's flags
(`devices.<gpu>.quick_start`), and `port --gpu GPU` prints the command for another GPU.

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

The target set (`loom_port/targets.json`) is the top 500 chat LLMs from loom-skills' `rank_models.py`, one entry per
model. `.github/scripts/targets_refresh.py` drops duplicates (the same Q4_K_M repo, model name or file) and models that
don't write chat replies (classifiers, decision models, non-causal models), and keeps the first 500 that pass:

```bash
python rank_models.py --top 800 --max-gb 80 --pages 13 --trending-pages 4 -o ranked.json   # loom-skills skills/loom-fleet/scripts
python .github/scripts/targets_refresh.py check ranked.json -o checked.json
python .github/scripts/targets_refresh.py build ranked.json checked.json                   # writes loom_port/targets.json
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

`.github/workflows/draft-sync.yml` runs these steps after every merge to main that touches `loom_port/`, `corpus/` or
the scripts, on a DevLab Strix Halo runner and with no LLM. A target that gets no verdict in a run (a timeout, a download
error) keeps its repo. A plan that would delete more than 20 repos is refused; run the workflow by hand with a higher
`max_delete` once the coverage is right. Use `dry_run` to see the plan and build states without changing loom-draft.

### Open issues for new trending models

`trending.yml` runs every night. It opens an issue (label `new-model`) for each chat LLM in the top 20 of the Hugging
Face trending list that loom-port doesn't support yet, at most once per model. A model gets an issue only if it meets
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
`issues` events (subject `repo:loom-fun/loom-port:ref:refs/heads/main`, audience `https://api.anthropic.com`). Claude
gets no GitHub credentials; the workflow pushes after it exits. A PR opened with the workflow's own token doesn't start
`gates.yml`; set a `LOOM_BOT_TOKEN` secret (a bot or app token) for one that does. The repository variable
`CLAUDE_MODEL` picks the model.

### The report page

`docs/index.html` presents the [report](https://improved-fortnight-5yrqgm6.pages.github.io/) with numbers that `report.yml` re-checks every 6 hours (or with
`gh workflow run report.yml`). It runs `evaluate` on a GitHub runner, `port` on every model of the target set
(`loom_port/targets.json`) on a DevLab Strix Halo runner, 10 at a time, and reads the loom-draft and loom-fun cards on
Hugging Face. `docs/build_data.py` then writes `docs/assets/report-data.js` and commits it. If a job fails, its
section keeps the previous values, and the page marks them as stale. The site is served by GitHub Pages from `main`,
folder `/docs`, which has to be enabled once in the repo settings.

### Reproduce the evaluation

```bash
loom-port evaluate              # each model built exactly as port would build it
loom-port evaluate --use all    # with every validated input: the regression check, 44/44
```

Both rebuild the reference set, every model of `loom_port/support.json`: the 25 published ones and the 19 ports
loom-port validated on hardware. They read only `corpus/` and download nothing.

Each takes about 30 s on a 32-thread CPU. `--use tuning,build,...` gives back only some of the published
inputs. See [evaluation.md](evaluation.md).

## What's in the repo

| path | what it is |
|---|---|
| `loom_port/cli.py` | the commands: `triage`, `port`, `evaluate`, `record`, `support`, `drafters` |
| `loom_port/triage.py`, `port.py`, `evaluate.py`, `record.py` | one module per command; `triage.stops` decides when `port` stops |
| `loom_port/coverage.py`, `support.py`, `support.json` | the "N% already validated" estimate, the kernels no validated model has, and the one list of validated models (loom-fun's and loom-port's: units, build settings, files, evidence) that `port` and `evaluate` both read |
| `loom_port/drafters.py`, `drafters.json` | the drafter measured on hardware for each GGUF repo (imported from the loom-fun packages) |
| `loom_port/workspace.py` | runs the generator in place on header stubs in a work directory |
| `loom_port/corpus.py`, `gguf_header.py`, `hf.py`, `loom_ir.py` | reading the corpus (for `evaluate`), GGUF headers, Hugging Face repos and `.loom` kernels |
| `loom_port/generator/` | the package generator: header to config (`inspect_gguf.py`), config to package (`build.py`), per-GPU presets and Quick starts (`presets.py`); per-architecture code gated on the kits of `kits.py` (`flint`, `gemma4`, `glimmer`, `gpt-oss`, `inkling2`, `lfm2moe`) |
| `loom_port/catalogs/` | hand-written catalog packages served instead of generated programs (`qwen4exp`) |
| `loom_port/choices/` | the build choices per architecture, device and model that the generator resolves, and the devices (memory, build budget, preset source, measured results) |
| `corpus/` | the reference set, the test payload of `evaluate` and not an input of `port`: every reference model's header dumps, validated config, tokenizer and expected kernels and presets (`headers/<slug>/`); a published model's expected kernels come from its package on Hugging Face, at the revision `support.json` pins |

The generator and choices started as a copy of [loom-skills](https://github.com/loom-fun/loom-skills) at tag
`sdk0.2.0-u5` (commit `33c407da`, MIT, see `LICENSE-loom-skills` and `THIRD_PARTY_NOTICES.md`). loom-port doesn't depend
on loom-skills; all changes are made here.
