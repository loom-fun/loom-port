<p align="center">
  <img src="docs/assets/loom-port.png" alt="Loom Port" width="1000">
</p>

<p align="center">
  <b>Convert GGUFs to Loom in seconds, with no LLM, and run them faster than llama.cpp.</b>
</p>

<p align="center">
  <a href="https://loom-fun.github.io/loom-port/">Live report</a> ·
  <a href="https://huggingface.co/loom-draft">Converted models</a> ·
  <a href="docs/guide.md">Guide</a> ·
  <a href="docs/evaluation.md">Evaluation</a>
</p>

---

> [!IMPORTANT]
> **This project is an experiment, not a product.** It roughly explores the feasibility of, and the different ways in
> which, a lookup-and-specialize converter can be built. It is not aimed at becoming the central Loom converter, but at
> serving as a reference design others can use and iterate on. We encourage you to fork it and build your own
> variations.

[Loom](https://loom-fun.dev) is an MLIR-like intermediate representation that is very friendly to LLMs. Loom models
are often significantly faster than llama.cpp, but each one usually takes an AI agent hours to port.

**loom-port builds the Loom package straight from the GGUF header.** If everything a model needs was already validated
on hardware in another model, the package is generated on the spot. If not, loom-port stops and lists exactly what is
missing, instead of guessing.

- **~80%** of the top 500 chat models on Hugging Face convert with no LLM.
- **~50% faster prompt processing** than llama.cpp ROCm on a Strix Halo on average, with faster decode too.
- **Seconds per model**, with no GPU and no weight download.
- **300+ converted models** published on [Hugging Face](https://huggingface.co/loom-draft).

<sub>Up-to-date numbers are in the <a href="https://improved-fortnight-5yrqgm6.pages.github.io/">live report</a>, re-checked every 6 hours.</sub>

## Quick start

```bash
pip install git+https://github.com/loom-fun/loom-port
loom-port Qwen/Qwen2.5-0.5B-Instruct-GGUF
```
<img src="docs/assets/loom-port-demo.svg" alt="loom-port converting Qwen/Qwen2.5-0.5B-Instruct-GGUF in the terminal">

<details>
<summary>Show as text</summary>

```
  loom-port  Qwen/Qwen2.5-0.5B-Instruct-GGUF

  ✓ Finding the GGUF        qwen2.5-0.5b-instruct-q4_k_m.gguf
  ✓ Reading the header      qwen2 architecture, 0.5 GB of weights  3s
  ✓ Kernel coverage         ████████████████████  96% validated · 4% re-specialized · 0% new
  ✓ Model config            nothing needs review
  ✓ Tokenizer               generated from the GGUF  5s
      agrees with Qwen/Qwen2.5-0.5B-Instruct on 32/32 probe texts
  ✓ Build settings          no drafter, 75 GiB memory budget
  ✓ Building the package    254 kernels/programs, 32,768 context, 98,304 KV pool  6s
      236 identical to a validated package (98% of lines), 18 never validated (listed in the log)
  ✓ Pinning the weights     0.5 GB in 1 file, at commit 9217f5d

  ────────────────────────────────────────────────────────────────────────
  ✓ Qwen2.5-0.5B-Instruct is ready for Loom  (17s)
  ────────────────────────────────────────────────────────────────────────
```

</details>

If the model needs something no validated model has, loom-port stops before building and lists what is missing.

## How it works

- **Reliable generation.** A small reference set of models is validated on real hardware: kernel tests, and end-to-end
  checks against llama.cpp. A new model is broken into requirement units read from its GGUF header (architecture,
  tensor roles, weight formats and shapes, metadata keys). If every unit appears in a reference model, the package is
  built in seconds.
- **Re-specialization.** A unit that differs only in sizes or settings (a new matrix shape, another sliding window)
  reuses the validated kernel or setting, specialized to the new values. A unit that is genuinely new stops the port.
- **Feedback loop.** The top Hugging Face models are tracked and benchmarked automatically, and gaps found along the way
  turn into fixes to the generator.

```
$ loom-port triage unsloth/Qwen3-32B-GGUF
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already validated, 21% re-specialized by the generator, 0% new
config  : inspect_gguf.py (kit none)
chat    : derived from the template, every probe OK or unsupported by it
verdict : NO LLM - build, then the golden/e2e check (every kernel has a validated twin)
```

## Explore 300+ converted models

The point of loom-port is to let you convert your own models. To show what it can do, we also published many of the
models we converted to [Hugging Face](https://huggingface.co/loom-draft). Here they are sorted by speedup over llama.cpp
ROCm on a Strix Halo. Search all of them on the [project page](https://loom-fun.github.io/loom-port/#models).

<a href="https://loom-fun.github.io/loom-port/#models"><img src="docs/assets/models.png" alt="Converted models on loom-draft, sorted by speedup over llama.cpp ROCm on a Strix Halo"></a>

## Limitations

- **One quantization: Q4_K_M.** Every experiment used Q4_K_M GGUFs. We still need to find out how well the approach
  generalizes to other quantizations.
- **One platform: Ryzen AI Halo.** Every model was converted and measured on Ryzen AI Halo (Strix Halo). We still need
  to see how the approach extends to other hardware architectures.
- **Accuracy: beyond llama.cpp parity.** Today a generated model is checked end to end against llama.cpp on the same
  weights. That shows the two agree, not that either is accurate. We still need deeper accuracy tests, such as
  perplexity and task benchmarks, and checks at long context.

## Learn more

- [Guide](docs/guide.md): every command, the reference and target sets, adding an architecture, and the automation.
- [Evaluation](docs/evaluation.md): how the generator is tested against the reference models, and its limits.
- [Live report](https://improved-fortnight-5yrqgm6.pages.github.io/): coverage, speedup and conversion time, re-checked
  every 6 hours.

## Acknowledgements

The generator started as a copy of [loom-skills](https://github.com/loom-fun/loom-skills) (MIT). See
[`LICENSE-loom-skills`](LICENSE-loom-skills) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

If loom-port is useful to you, consider giving it a star.
