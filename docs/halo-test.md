# Testing loom-next on 11 unseen models (Strix Halo)

**Every model loom-next built ran correctly on the GPU (5/5). It stopped before building the other 6 and said why.
None was silently wrong.**

None of these 11 models is published on [loom-fun](https://huggingface.co/loom-fun). Each package came straight from
`python loom_next.py port <repo> --quant Q4_K_M`, with no changes to loom-next and no LLM.

## Setup

* **Port:** run on a Windows desktop with the kit at `loom-skills` commit `8467b588`.
* **Run:** on a Linux Strix Halo (gfx1151, 64 GB GPU memory) with `hrx-loom` 0.1.0 and `loom-serve`.
* **End-to-end check:** each built package was run like this:
  1. Download the real Q4_K_M weights and serve the package.
  2. Ask three smoke questions: the capital of France, counting to 10, and writing `is_prime`.
  3. Run the loom-skills correctness gates (`gates.sh`, `LEVEL=dev`) against llama.cpp ROCm b1378 on the same GGUF.

The dev gates check five things:

* **consistency:** a request gives the same output alone as when run alongside others.
* **agent:** a tool-calling loop.
* **golden and compare:** short prompts and 1k/2k-token documents, compared with llama.cpp.
* **sampling:** temperature 0 matches greedy decoding, and a fixed seed reproduces.
* **vision:** run only when the model has a projector.

## Built and run

| model | type | port | GPU result |
|---|---|---|---|
| NousResearch Hermes-4-14B | fine-tune of Qwen3-14B | 96 s | all gates pass; 10/14 replies identical to llama.cpp |
| nvidia OpenCodeReasoning-Nemotron-7B | fine-tune of Qwen2.5-7B | 69 s | all gates pass; 10/14 identical |
| Qwen QwQ-32B-Preview | fine-tune of Qwen2.5-32B | 68 s | all gates pass; 14/14 identical |
| Qwen2.5-3B-Instruct | new size | 69 s | all gates pass; 7/14 identical |
| Qwen3.5-27B (with vision) | new size | 91 s | all 7 gates pass, including vision and the agent loop with thinking off; 14/14 identical |

Replies that weren't identical diverged only at near-tie tokens, which the gate accepts. No prompt was flagged as bad.

Every package compiled on the GPU in about 3 s with 0 errors and answered the smoke questions correctly. Most kernels
were already published, since these models reuse their base model's architecture. QwQ-32B had 8 kernels and
Qwen2.5-3B had 51 that no published package contained, and both passed anyway.

Two behaviours belong to the models themselves, and llama.cpp shows them too. Nemotron-7B writes its `<think>`
reasoning into the reply and never called a tool in the agent loop. Qwen3.5-27B thinks at length, and once used all
1,500 allowed tokens before writing code.

## Stopped before building

| model | type | why loom-next stopped |
|---|---|---|
| gemma-3-4b-it | new size | linear ×8 RoPE scaling, which the kit doesn't implement (the only published Gemma 3 is the 1B) |
| gemma-3-12b-it | new size | the same RoPE scaling |
| Qwen3-VL-2B-Instruct | new size | the kit only guesses the RoPE type for the `qwen3vl` architecture |
| openai gpt-oss-safeguard-20b | fine-tune of gpt-oss-20b | its chat template formats tools and reasoning history differently from gpt-oss-20b's |
| Qwen3Guard-Gen-8B | fine-tune of Qwen3-8B | its safety-classifier template can't be turned into a chat block |
| Huihui-Qwen3-8B-abliterated-v2 | fine-tune of Qwen3-8B | the kit couldn't derive a chat block from its template |

The `huihui-ai` repo has no GGUF, so `mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF` was used.

## Takeaways

* **Fine-tunes:** fine-tunes that keep the base model's chat format port with no LLM. Fine-tunes that change the
  template (safety classifiers, a custom gpt-oss format) are caught by the kit's chat probes.
* **New sizes:** a new size of a published family works when it uses the same features, as with Qwen2.5 and Qwen3.5.
  Gemma 3 above 1B adds RoPE scaling, so it's flagged.
* **Not tested:** the 6 stopped models weren't forced through to check that building them would actually have
  failed.
* **Speed:** speed wasn't measured. Packages are built without a drafter, so they have no speculative decoding.
