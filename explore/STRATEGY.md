# Reusing the loom-fun hub to port models without an LLM

Corpus: the 51 published `loom-fun` packages (weights-free mirror in `../hub`, ~250 MB) plus the fleet's GGUF header
dumps (`loom-skills/fleet`). Every number below is leave-one-out: a model is judged with its own package hidden.

## The finding that decides the strategy

A published package is not really a set of kernels. It is a pure function of three things:

    package = kit(version) ( GGUF header , reviewed llm_config.json )

and the reviewed config is almost entirely `inspect_gguf.py(header)` plus a small review delta:

| measurement (51 models) | result |
|---|---|
| rebuild from each model's own reviewed config (control) | 50/51 byte-identical programs |
| keys the review changed vs `inspect_gguf.py` | 26 in total, 16 of them the same `mrope` fix |
| derived chat block == published chat block | 47/51 |
| rebuild from header + review rules learned from the *other* 50 packages | **45/51** reproduce the control |
| of the 6 others, flagged *before* building | 5 (the 6th is a speed knob: correct but different kernels) |

So the hub's value is a dataset of (GGUF header -> review correction) pairs and a library of validated kernels,
not kernel text to splice in. The kernel text is a cache that verifies a build; the generator is the solver.

## Strategies explored

| # | strategy | code | result | verdict |
|---|---|---|---|---|
| 1 | kernel library: hash every published block, reuse exact matches | `loomir.py`, `build_index.py`, `exp1_reuse.py` | median 83% of blocks / 65% of lines already exist byte-for-byte | good *metric*, bad *mechanism*: the shapes are baked into the big kernels |
| 2 | kernel templates: abstract the numbers, learn each "hole" as a formula of the config | `holes.py`, `exp2_respecialize.py` | ~1% more kernels solved | dead end: the constants come from generator logic, not formulas |
| 3 | header-only signature coverage (tensor roles, formats, shapes, arch metadata) | `exp3_signatures.py` | rank correlation 0.85 with real reuse (strategy 1); flags new ops (MXFP4, LongRoPE, Mamba-2) | the banner's "N % of kernels" number, seconds, no build |
| 4 | generator replay with the config taken from the org (own / bare inspect / closest sibling) | `exp4_generator.py` | own 50/51, sibling 25/51, bare inspect 20/51 | the generator is the right solver; a sibling's config is too coarse |
| 5 | chat glue reuse (template hash vs derived block) | `exp5_chat.py` | identical templates 43%, identical derived blocks 61% | key on the derived block, not the template |
| 6 | **learn the reviewer**: per-arch correction rules + novelty gates | `exp6_review.py`, `exp4_generator.py --modes learned` | 45/51 reproduce the control, 0 wrong rules applied | **recommended core** |

### How strategy 6 learns review without an LLM
* **Correction rules**: `(arch, key) -> value`, kept only if a reviewer actually changed that key, at least 2 models
  support it and they all agree. Keys that `inspect_gguf.py` already gets right are never overridden. (Without the
  support >= 2 rule, one model's speed knob `rdna4_f16_ffn` was copied into 5 other Gemma 4 models.)
* **Chat rules**: derived chat block -> reviewed chat block. This fixed Qwen3-*-Instruct-2507: the kit's heuristic says
  "always thinking", the reviewers said "never", and both 2507 models derive the same block.
* **Novelty gate**: a rule is not applied when the target's header has a related key that none of the supporting
  models had. MiniCPM-V-4.7 is `qwen35moe` but carries `rope.section_order = zyxt`; its reviewer did *not* apply the
  family's `mrope`, and the gate flags it instead of copying the rule.
* **Implication gate**: if >= 80% of the corpus models with header key H needed reviewed key K, a target with H but
  no K is flagged (`rope.dimension_sections` -> `mrope` turned the 3 silent Qwen-VL misses into flags).
* **Kit self-checks**: `inspect_gguf.py`'s own `WARNING:` lines and `chat FAIL` lines count as flags. This catches
  what the header signature misses: gemma-3-4b looked like 0% new work, but its x8 linear RoPE scaling is unsupported.

## Recommended design (pick this one)

`triage.py` is a working prototype of the first screen (header only, ~30 s, no LLM):

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already published, 21% re-specialized by the kit, 0% new
config  : kit starter inspect_gguf.py + 0 learned review rule(s) []
verdict : NO LLM - build with the kit, then the golden/e2e check (all kernels have published twins)

== bartowski-MiniCPM-V-4.7-35B-A3B-loom  (arch qwen35moe)
kernels : 91% already published, 7% re-specialized by the kit, 2% new
           new  meta:rope.section_order=zyxt
flag    : 'mrope' - the reviewed corpus never decided it with header key(s) ['rope.section_order']
verdict : LLM needed for 2 item(s): port op meta:rope.section_order=zyxt; review 'mrope'
```

Pipeline of the real tool:
1. **Harvest** (offline, incremental): mirror every loom-fun package, keep for each one the kit version, header dump,
   `inspect_gguf.py` output, reviewed config, and the L0 hash of every kernel with its validation status. Derive the
   rules (strategy 6) and the signature corpus (strategy 3).
2. **Triage** a new GGUF: header via HTTP range reads -> coverage banner + config with learned rules + flags.
3. **No flags, no new ops**: build with the kit (20-120 s on CPU). Every kernel whose L0 hash equals a validated
   published kernel inherits its test results, so only the end-to-end golden check runs. Zero LLM calls.
4. **Otherwise** the LLM gets a precise work list (the new ops, the flagged keys, the chat review) on top of a config
   that is already 95%+ right, instead of a port from scratch. Its accepted answers become new rules on the next harvest.

## Known gaps / what to do next
* The fleet's unflagged misses: new architectures with no sibling (Flint's `extra_eos_ids`, Muse-Glimmer's norm eps),
  product choices (`context_length`), and speed knobs (`rdna4_f16_ffn`, `gemm_n_fastest`). Speed knobs belong to an
  autotune step, not to review.
* Rules are per arch; header-derived rules (e.g. `mrope.sections == rope.dimension_sections` across archs) would also
  cover single-model families such as Qwen2.5-VL.
* The implication gate has false positives (Qwen3.8-Flash-Next got an `mrope` flag from an SSM key); acceptable since
  a flag costs one LLM review, a silent miss costs a broken package.
* Only 51 packages: rule support is thin. Precision should be re-measured as the hub grows.
* Windows: `gguf_stub.write_stub` zero-fills tens of GB per model on NTFS; `stub.py` (sparse + last-byte extend) is
  what made the fleet rebuild 5-10x faster. Worth upstreaming to `loom-skills/fleet`.

## Files
`loomir.py` IR splitter/hasher, `build_index.py` block index, `exp1`..`exp6` experiments, `stub.py` fast stubs,
`triage.py` banner prototype. Results: `exp3.json`, `exp4_out/results.json`, `exp4_learned/results.json`, `exp6.json`.
