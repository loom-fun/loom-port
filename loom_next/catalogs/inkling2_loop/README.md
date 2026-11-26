# Inkling-2-Mini (arch `inkling2_loop`): a catalog package for one GGUF

The generator builds Inkling-2 (kit `inkling2`, `generator/gen_inkling2.py`), but the published loom-fun package
[`loom-fun/unsloth-Inkling-2-Mini-loom`](https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom) (revision
`53127fe`) does more than a generated one: it drafts with the mainline DSpark drafter, takes images (`inkling2v`), calls
tools in Inkling's own format, keeps the 40 sliding-window layer visits in a per-row ring instead of the KV pool (262144
tokens of context in ~36 GB), and is performance-tuned. This directory carries that package unchanged, for the one GGUF it
was written for: unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf` at revision `8078d14` (`catalog.json` `match.header_sha256`).
Every other `inkling2_loop` GGUF (other quants of the same repo) goes to the generator.

| File | What it is |
|---|---|
| `catalog/catalog.json` | the GGUF it serves (header sha256), its drafter and projector, variant/preset, memory figures, SDK pin |
| `catalog/model.json`, `catalog/program/**` | the published package's `model.json` and programs, byte for byte |
| `catalog/weights.loom`, `draft_weights.loom`, `head_weights.loom` | its load-time weight policies (bf16-exact router and loop-controller copies, the drafter's head map), byte for byte |
| `catalog/llm_config.json` | its `llm_config.json`: `catalog.py` starts from it (`"llm_config": true`), so the chat block (`call_format` `inkling2`, the thinking toggle, `nonspecial_tokens`) and the drafter block are the package's own |

Differences from the other catalog (`qwen4exp`), handled by `generator/catalog.py`:

* **Drafting** is a parameter of the served variant (`parameters.draft`, `catalog.json` `"draft": {"kind": "dflash"}`), not
  a separate MTP variant. `--draft none` serves the same variant at `draft_depth` 0, as the package's own undrafted runs do;
  `model_target.json` is that draft-off twin (the spec gate).
* **Vision** is a parameter of the same variant (`"vision"` without `"variant"`): always served.
* **Tokenizer:** the Hugging Face `thinkingmachines/Inkling-2-Mini` one, with the chat markers of `chat.nonspecial_tokens`
  made non-special (the control program reads them back as text): equal to the published `tokenizer.json`.
* **Files:** `port` fetches `source.extra` (the DSpark drafter and `mmproj-F16.gguf`) next to the GGUF.

Check: `python -m loom_next evaluate --slugs unsloth-Inkling-2-Mini-loom` (IDENTICAL: every program and the presets).
Refresh from a new published revision: download it, copy `model.json`, `program/`, the three `*_weights.loom` and
`llm_config.json` here, update `match` / `source.revision` if the GGUF changed, and the support.json entry's revision.
