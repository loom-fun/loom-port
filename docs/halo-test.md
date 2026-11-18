# Testing loom-next on 10 unseen models (Strix Halo)

**Every model loom-next built ran correctly on the GPU (5/5). It stopped before building the other 5 and said why.
None was silently wrong.**

None of these 10 models is published on [loom-fun](https://huggingface.co/loom-fun). Each package came straight from
`python -m loom_next port <repo> --quant Q4_K_M`, with no changes to loom-next and no LLM.

## Setup

* **Port:** run on a Windows desktop with the generator copied from `loom-skills` tag `sdk0.2.0-u5` (commit `33c407da`).
* **Run:** on a Linux Strix Halo (gfx1151, 64 GB GPU memory) with `hrx-loom` 0.2.0 from PyPI and `loom-serve`, using
  the Strix Halo flags of the loom-fun cards (`--pool_backing=fixed --parameter_mode=preload`).
* **End-to-end check:** each built package was run like this:
  1. Download the real Q4_K_M weights and serve the package.
  2. Ask three smoke questions: the capital of France, counting to 10, and writing `is_prime`.
  3. Run the loom-skills correctness gates (`loom-benchmark/scripts/gates.sh`, `LEVEL=dev`) against llama.cpp ROCm b1378 on the same GGUF.

The dev gates check five things:

* **consistency:** a request gives the same output alone as when run alongside others.
* **agent:** a tool-calling loop.
* **golden and compare:** short prompts and 1k/2k-token documents, compared with llama.cpp.
* **sampling:** temperature 0 matches greedy decoding, and a fixed seed reproduces.
* **vision:** run only when the model has a projector.

## Built and run

| model | type | port | GPU result |
|---|---|---|---|
| NousResearch Hermes-4-14B | fine-tune of Qwen3-14B | 53 s | all gates pass; 10/14 replies identical to llama.cpp |
| nvidia OpenCodeReasoning-Nemotron-7B | fine-tune of Qwen2.5-7B | 52 s | all gates pass; 10/14 identical |
| Qwen QwQ-32B-Preview | fine-tune of Qwen2.5-32B | 52 s | all gates pass; 14/14 identical |
| Qwen2.5-3B-Instruct | new size | 51 s | all gates pass; 7/14 identical |
| Qwen3.5-27B (with vision) | new size | 71 s | all 7 gates pass, including vision and the agent loop with thinking off; 14/14 identical |

Port times are for all 10 models ported at once. Replies that weren't identical diverged only at near-tie tokens,
which the gate accepts. No prompt was flagged as bad.

Every package compiled on the GPU with 0 errors, was ready to serve 6–21 s after `loom-serve` started (weights
preloaded), and answered the smoke questions correctly. Most kernels were already published, since these models reuse
their base model's architecture. QwQ-32B had 7 kernels and Qwen2.5-3B had 50 that no published package contained, and
both passed anyway.

The same 10 models were first tested with the 0.1.0 generator (`8467b588`) on `hrx-loom` 0.1.0. Every verdict was the same:
the same 5 built and passed all gates with the same number of replies identical to llama.cpp, and the same 5 stopped
for the same reasons.

Two behaviours belong to the models themselves, and llama.cpp shows them too. Nemotron-7B writes its `<think>`
reasoning into the reply and never called a tool in the agent loop. Qwen3.5-27B thinks at length, and once used all
1,500 allowed tokens before writing code.

## Stopped before building

| model | type | why loom-next stopped |
|---|---|---|
| gemma-3-4b-it | new size | linear ×8 RoPE scaling, which the generator doesn't implement (the only published Gemma 3 is the 1B) |
| gemma-3-12b-it | new size | the same RoPE scaling |
| Qwen3-VL-2B-Instruct | new size | the generator only guesses the RoPE type for the `qwen3vl` architecture |
| openai gpt-oss-safeguard-20b | fine-tune of gpt-oss-20b | its chat template formats tools and reasoning history differently from gpt-oss-20b's |
| Huihui-Qwen3-8B-abliterated-v2 | fine-tune of Qwen3-8B | its GGUF has no chat template, so the generator couldn't derive a chat block |

The `huihui-ai` repo has no GGUF, so `mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF` was used.

## Takeaways

* **Fine-tunes:** fine-tunes that keep the base model's chat format port with no LLM. Fine-tunes that change the
  template, or ship without one, are caught by the generator's chat probes. gpt-oss-safeguard, for example, ships OpenAI's
  original gpt-oss template rather than the Unsloth-fixed one the published gpt-oss-20b uses.
* **New sizes:** a new size of a published family works when it uses the same features, as with Qwen2.5 and Qwen3.5.
  Gemma 3 above 1B adds RoPE scaling, so it's flagged.
* **Not tested:** the 5 stopped models weren't forced through to check that building them would actually have
  failed.
* **Speed:** speed wasn't measured. Packages are built without a drafter, so they have no speculative decoding.

## Next steps

Kernels were never the problem: even the 5 stopped models had 93–100% of their kernels published. Every stop came
from a missing generator feature or from config and chat-template metadata, which points to these fixes:

1. **Learn which generator warnings past reviewers accepted.** Fixes Qwen3-VL-2B.
   * Both published Qwen3-VL packages (4B and 8B) trip the same `rope_type 'neox' is a guess` warning, and their
     reviewers kept the generator's value.
   * The other setting the 2B needed, `mrope`, is already learned.
   * Treating these warnings as resolved would also remove 10 of the 15 unnecessary stops in the
     [52-model evaluation](evaluation.md).
2. **Inherit the chat template from the base model.**
   * Huihui's GGUF has no `tokenizer.chat_template`, but its header names `Qwen/Qwen3-8B`, which is published, as its
     base model.
   * gpt-oss-safeguard's template differs from the published gpt-oss-20b's only by Unsloth's known fixes (tool-call
     arguments, `developer_instructions`, thinking in history).
   * In both cases, reusing the base model's reviewed chat block should work. The GPU agent gate has to confirm it.
3. **Add linear RoPE scaling to the generator (`loom_next/generator/`).** This unlocks Gemma 3 4B, 12B and 27B.
   The 27B also needs its query scale. The generator lives in loom-next, so this fix is made here.

These three steps should take this set from 5 working models to all 10. That's a projection until each model passes
the gates.
