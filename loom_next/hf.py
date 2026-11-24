"""Hugging Face lookups: the GGUF files of a repo and a tokenizer.json matching a GGUF vocabulary."""
import json
import re
import sys

from .coverage import kv_value


def url(repo, path, revision="main"):
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


def pick_gguf(repo, quant="Q4_K_M", revision="main"):
    """-> (the QUANT GGUF, first part when split; the repo's mmproj, F16 preferred, or None), at REVISION."""
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo, revision=revision) if f.endswith(".gguf")]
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


def card_base_models(repo):
    """The base_model list of a repo's model card ([] when missing or unreadable)."""
    from huggingface_hub import HfApi
    try:
        card = HfApi().model_info(repo, expand=["cardData"]).card_data
    except Exception:  # noqa: BLE001
        return []
    base = (card or {}).get("base_model") if card else None
    return [b for b in ([base] if isinstance(base, str) else base or []) if isinstance(b, str) and "/" in b]


def vocab_diff(tok, tokens):
    """Ids where tokenizer.json (model vocabulary + added tokens) and the GGUF token list disagree, and the GGUF's ids past
    the tokenizer's last one."""
    v = tok.get("model", {}).get("vocab")
    ids = {i: t for t, i in v.items()} if isinstance(v, dict) else {i: e[0] for i, e in enumerate(v or [])}
    ids.update({t["id"]: t["content"] for t in tok.get("added_tokens", [])})
    bad = [i for i, t in ids.items() if i >= len(tokens) or tokens[i] != t]
    return bad, len(tokens) - (max(ids) + 1 if ids else 0)


def added_missing(tok, accepted, tokens):
    """The tokens of the closest of the GGUF's accepted added-token lists that tokenizer.json does not have as added tokens,
    among the ids it covers (chat markers must stay atomic; GGUF ids past the tokenizer's last one cannot be produced)."""
    _, pad = vocab_diff(tok, tokens)
    have = {(t["id"], t["content"]) for t in tok.get("added_tokens", [])}
    return min(([t for t in lst if t["id"] < len(tokens) - pad and (t["id"], t["content"]) not in have] for lst in accepted),
               key=len)


def merges_differ(tok, merges):
    """Whether tokenizer.json's BPE merges differ from the GGUF's (False when the GGUF has none)."""
    if merges is None:
        return False
    return [m if isinstance(m, str) else " ".join(m) for m in tok.get("model", {}).get("merges") or []] != merges


def find_tokenizer(repo, d, accepted, tokens, merges=None):
    """An HF tokenizer.json whose vocabulary is the GGUF's, id for id (the GGUF may pad past it), and that has every token
    of one of the GGUF's accepted added-token lists within its ids as an added token (so chat markers stay atomic).
    Preferred, in order: added tokens exactly one of the accepted lists and the GGUF's BPE merges; the GGUF's merges; the
    rest. The first candidate of the best kind wins. Candidates: the repo card's base_model, the GGUF's
    general.base_model.* repos, the repo without -GGUF, then those base models' own base_model (gated or missing repos
    skipped). -> (repo, path) or (None, None)."""
    from huggingface_hub import hf_hub_download
    kv = {e["key"]: kv_value(e) for e in d["kv"] if e["key"].startswith("general.base_model.")}
    gguf_base = [kv.get(f"general.base_model.{i}.repo_url", "").split("huggingface.co/", 1)[-1].strip("/")
                 for i in range(int(kv.get("general.base_model.count") or 0))
                 if "huggingface.co/" in (kv.get(f"general.base_model.{i}.repo_url") or "")]
    first = card_base_models(repo) + gguf_base
    cands = list(dict.fromkeys(first + [repo.removesuffix("-GGUF").removesuffix("-gguf")]
                               + [c for f in first for c in card_base_models(f)]))
    best, best_rank = (None, None), 3
    for cand in cands:
        try:
            p = hf_hub_download(cand, "tokenizer.json")
        except Exception as ex:  # noqa: BLE001
            print(f"    {cand}: no tokenizer.json ({type(ex).__name__})")
            continue
        tok = json.load(open(p, encoding="utf-8"))
        bad, _ = vocab_diff(tok, tokens)
        if bad:
            print(f"    {cand}: {len(bad)} vocabulary ids differ from the GGUF's (first: id {bad[0]})")
            continue
        missing = added_missing(tok, accepted, tokens)
        if missing:
            print(f"    {cand}: {len(missing)} GGUF control tokens are not added tokens (first: {missing[0]['content']!r})")
            continue
        if merges_differ(tok, merges):
            print(f"    {cand}: BPE merges differ from the GGUF's")
            rank = 2
        elif [{"content": t["content"], "id": t["id"]} for t in tok["added_tokens"]] not in accepted:
            print(f"    {cand}: added tokens are not exactly the GGUF's control tokens")
            rank = 1
        else:
            rank = 0
        if rank < best_rank:
            best, best_rank = (cand, p), rank
        if rank == 0:
            break
    if best_rank == 2:
        print(f"    no candidate has the GGUF's exact merges; using {best[0]}")
    return best
