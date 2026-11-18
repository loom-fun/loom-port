# generator/draft: speculative decoding

build.py loads these when a build has a drafter (`--draft`, or the MTP block / drafter / assistant in `cfg.json`).

| File | Role |
|---|---|
| `gen_draft.py` | target verification, device acceptance and the MTP drafter (gen_llm.py imports it when `LLM_DRAFT` is set) |
| `gen_dflash.py` | DFlash / DFlash2 block-diffusion drafters (GGUF arch `dflash`) |
| `gen_assist.py` | Gemma 4 assistant drafters (GGUF arch `gemma4-assistant`) |
| `gen_ngram.py` | prompt-lookup drafting, no drafter weights |
| `build_draft.py` | the serving glue build.py patches in when a drafter is selected |
| `prep_weights.py` | load-time weight preparation of drafter tensors |
| `find_drafter.py` | finds and downloads a DFlash drafter GGUF for a model |
