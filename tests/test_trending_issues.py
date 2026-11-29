""".github/scripts/trending_issues.py: a trending model gets an issue only when it meets the target set's criteria."""
import importlib.util
import os
import re
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("trending_issues", os.path.join(ROOT, ".github", "scripts", "trending_issues.py"))
ti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ti)

HUB = ti.HUB


def fake_rm(pages):
    """The part of loom-skills' rank_models.py scope reads, with the Hub replaced by pages ({url: json})."""
    def base_of(card, any_form=False):
        bm = (card or {}).get("base_model")
        return bm if isinstance(bm, str) else None
    return types.SimpleNamespace(
        EXCLUDE=r"abliterat|uncensor|heretic|merge|-base$", LLM_PIPES={"text-generation", "image-text-to-text", None},
        VARIANT=re.compile(r"(-gguf|-bf16|-fp16|-qat.*|-mobile.*|-unquantized)$", re.I),
        PREFER=["ggml-org", "unsloth", "bartowski", "lmstudio-community"], base_of=base_of,
        get=lambda url: next((v for k, v in pages.items() if url.startswith(k)), None))


def fake_tr(reasons=()):
    return types.SimpleNamespace(check_one=lambda api, e: {"arch": "llama", "reasons": list(reasons), "flags": []})


def tree(*files):
    return [{"type": "file", "path": p, "size": int(gb * 1e9)} for p, gb in files]


INFO = {"pipeline_tag": "text-generation", "cardData": {}, "safetensors": {"total": 8e9}}


def scope(model, info=INFO, pages=None, reasons=()):
    return ti.scope(fake_rm(pages or {}), fake_tr(reasons), None, 80.0, model, info, [])


def test_in_scope():
    pages = {f"{HUB}/api/models/unsloth/Foo-8B-GGUF/tree": tree(("Foo-8B-UD-Q4_K_M.gguf", 5), ("Foo-8B-Q4_K_M.gguf", 5),
                                                                ("mmproj-F16.gguf", 1))}
    e, why = scope("acme/Foo-8B", pages=pages)
    assert why is None and (e["q4_repo"], e["q4_files"], e["q4_gb"]) == ("unsloth/Foo-8B-GGUF", ["Foo-8B-Q4_K_M.gguf"], 5.0)


def test_too_large_before_any_gguf():
    e, why = scope("acme/Huge-708B", dict(INFO, safetensors={"total": 708e9}))
    assert e is None and "708.0B parameters" in why


def test_q4_over_max_gb():
    pages = {f"{HUB}/api/models/bartowski/Big-GGUF/tree": tree(("Big-Q4_K_M-00001-of-00002.gguf", 40.2),
                                                               ("Big-Q4_K_M-00002-of-00002.gguf", 40.2))}
    e, why = scope("acme/Big", dict(INFO, safetensors={}), pages)
    assert e is None and "80.4 GB, over 80 GB" in why


def test_no_plain_q4():
    pages = {f"{HUB}/api/models/unsloth/Foo-GGUF/tree": tree(("Foo-UD-Q4_K_M.gguf", 5), ("Foo-Q3_K_M.gguf", 4))}
    assert scope("acme/Foo", pages=pages) == (None, "no plain Q4_K_M GGUF on the Hub yet")


def test_rank_models_exclusions():
    assert "exclusions" in scope("someone/Foo-8B-Heretic")[1]
    assert "pipeline" in scope("acme/Foo", dict(INFO, pipeline_tag="text-to-image"))[1]
    user_tune = dict(INFO, cardData={"base_model": "acme/Foo"})
    assert "a user's derivative" in scope("someone/Foo-tuned", user_tune)[1]
    org = {f"{HUB}/api/organizations/nvidia/overview": {}, f"{HUB}/api/models/unsloth/Bolt-GGUF/tree": tree(("Bolt-Q4_K_M.gguf", 3))}
    e, why = scope("nvidia/Bolt", dict(INFO, cardData={"base_model": "google/gemma"}), org)
    assert why is None and e["derived_from"] == "google/gemma"


def test_targets_refresh_exclusions():
    pages = {f"{HUB}/api/models/unsloth/Foo-GGUF/tree": tree(("Foo-Q4_K_M.gguf", 5))}
    e, why = scope("acme/Foo", pages=pages, reasons=["non-causal (GGUF attention.causal = false)"])
    assert e is None and "non-causal" in why
