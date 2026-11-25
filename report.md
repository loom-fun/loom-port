# Loom Product Strategy Exploration - Programmatic Loom Model Generation

## Strategy Overview
### Current Strategy

Using AI agents to generate `.loom` files is ideal for maximum flexibility and day-0 support. In this strategy, we are required to maintain a set of up-to-date models on Hugging Face to decrease the burden on users to convert popular models. 

**User cost of running a model**

| Scenario | Technique | Time cost | Financial cost |
| --- | --- | --- | --- |
| Previously converted model | Download from Hugging Face | Negligible | Zero |
| Variant of previously converted model (size, quant, finetune) | Agentic generation | High | High |
| New unseen architecture | Agentic generation | High | High |

### Explored new strategy (loom.cpp)

The new strategt to be explored here consists of understanding whether it's feasible to construct an infrastructure where conversion of known architectures can be done quickly and programatically, avoiding our need to publish models on Hugging Face and avoiding the user's need to run local agentic generation themselves for known architectures. Agent local moves from "this is how you create a loom file" to "this is how you change our generator to generate your model".

**User cost of running a model**

| Scenario | Technique | Time cost | Financial cost |
| --- | --- | --- | --- |
| Known architecture (incl. size, quant, finetune variants) | Programmatic generation | Negligible (happens during model download) | Zero |
| New unseen architecture | Agentic generation (extending the generator) | High | High |

There is also a strategy where agentic generation is still done for all core models and programatic only for slight variants, but here we are investigating if we can do it all programatically.

## Success Criteria

For such a strategy to be feasible:
* Model conversion time must be negligible
* Model performance should be better or equivalent than models generated with agentic generation
* No LLM steps should be needed in programatic generation
* We should have confidence that we can get to 95-100% of llama.cpp support - A PoC would have to show at least 80% model coverage compared with llama.cpp.

## Early Results

All of the work below was done on a single STX Halo machine:

Two sets of models are used below:
* **The reference set:** the 66 models validated on a GPU (the 52 on loom-fun and 14 validated by loom-next), kept in
  `corpus/`. loom-next trusts these, and `port` only builds new models out of what they cover.
* **The target set:** 500 popular Hugging Face models (478 distinct) used to measure coverage. A target model that
  `port` builds with no LLM is **ported**. It isn't proven to work on a GPU until it is run there.

Results:

* 52/52 models available on loom-fun can be generated programatically with loom-next with identical performance.

* 320 of the 500 target models were ported and uploaded to hf (https://huggingface.co/loom-draft).

* The 300 models uploaded first can be tested by running Lemonade on branch `dholanda/loom_next`. The 20 added since have not been tested there yet.

### Conversion time

All 320 ported models were generated in 25 min on a single STX Halo. That is one model every 5s. During this experiment, 10 conversions ran in parallel. median conversion time was 31s, slowest 91s. I believe we can cut this in half or more by simply converting the entire stack to `c`.

### FAQ

#### How does this approach matches performance of 52/52 models on loom-fun?
* The conversion is done fully automatically, with two caveats:
    * A logic for automatically selecting draft models has not yet been implemented - those 52 models are part of a list where their draft models are written.
    * The same list contains tuning tweaks found by loom-skills when benchmarking that given model

#### What enabled `loom-next` to do this work programatically when compared to `loom-skills`?
* The agents common fixes were folded into the generator, preserving optimizations learned over running the skill over multiple models.
* Replaced the agent's judgment with a rule: build only when every requirement was already validated on hardware by a model of the reference set.

#### Do we have confidence that we can get to the 80% support needed for this PoC?
* Yes, since many of the models that were not converted yet are in categories we could easily target.

| Why not converted | Models | Fix |
| --- | --- | --- |
| New architecture | 58 | Port kernels (39 archs; top 11 cover 30 models) |
| No tokenizer.json found | 45 | Build the tokenizer from the GGUF, as llama.cpp does |
| Duplicate entries in the target set | 22 | None (478 distinct models) |
| Chat template not derived | 21 | Generator chat-probe fixes |
| New feature in a known architecture | 21 | Generator features (non-causal attention, fused weights, ...) |
| Other (generator limits, crashes) | 13 | Generator fixes (e.g. Gemma 3 RoPE scaling) |
| **Total** | **180** | |

### Opens
* Not all 300 models uploaded to HF had a tokenizer.json attatched to the original model. We had to manually search for one in some models. This step can also be done programatically in the future the same way llama.cpp does it.

