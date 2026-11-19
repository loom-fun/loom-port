"""Hugging Face lookups: the GGUF files of a repo and a tokenizer.json matching a GGUF vocabulary."""
import json
import re
import sys

from .coverage import kv_value


def url(repo, path):
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def pick_gguf(repo, quant="Q4_K_M"):
    """-> (the QUANT GGUF, first part when split; the repo's mmproj, F16 preferred, or None)."""
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".gguf")]
    main = [f for f in files if "mmproj" not in f.lower()]
    first = [f for f in main if "-of-" not in f or "00001-of" in f]
    fn = next((f for f in first if quant in f), None) or next((f for f in first if quant.lower() in f.lower()), None)
    if not fn:
        sys.exit(f"{repo}: no {quant} GGUF")
    mmproj = next((f for f in files if "mmproj" in f.lower() and "f16" in f.lower()), None) or \
        next((f for f in files if "mmproj" in f.lower()), None)
    return fn, mmproj


def parts(fn):
    """Every part of a split GGUF (NAME-00001-of-0000N.gguf), in order; [fn] for a single file."""
    m = re.search(r"-00001-of-(\d{5})\.gguf$", fn)
    if not m:
        return [fn]
    return [fn[:m.start()] + f"-{i:05d}-of-{m.group(1)}.gguf" for i in range(1, int(m.group(1)) + 1)]


def find_tokenizer(repo, d, accepted):
    """The first HF tokenizer.json whose added tokens are one of the GGUF vocabulary's accepted lists: the GGUF's
    general.base_model.* repos, then the repo without -GGUF (gated or missing repos skipped). -> (repo, path) or (None, None)."""
    from huggingface_hub import hf_hub_download
    kv = {e["key"]: kv_value(e) for e in d["kv"] if e["key"].startswith("general.base_model.")}
    cands = [kv.get(f"general.base_model.{i}.repo_url", "").split("huggingface.co/", 1)[-1].strip("/")
             for i in range(int(kv.get("general.base_model.count") or 0))
             if "huggingface.co/" in (kv.get(f"general.base_model.{i}.repo_url") or "")]
    for cand in dict.fromkeys(cands + [repo.removesuffix("-GGUF").removesuffix("-gguf")]):
        try:
            p = hf_hub_download(cand, "tokenizer.json")
        except Exception as ex:  # noqa: BLE001
            print(f"    {cand}: no tokenizer.json ({type(ex).__name__})")
            continue
        if [{"content": t["content"], "id": t["id"]} for t in json.load(open(p, encoding="utf-8"))["added_tokens"]] in accepted:
            return cand, p
        print(f"    {cand}: added tokens differ from the GGUF vocabulary")
    return None, None
