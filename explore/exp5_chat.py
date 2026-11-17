"""Experiment 5: the chat glue (prompt format, tool calls, thinking switch) is data too (leave-one-out).

  template : the GGUF's Jinja chat template (content-addressed blob in fleet/blobs) is byte-identical to another model's
  block    : the reviewed llm_config.json "chat" block is identical to another model's (then control.loom is too)
"""
import collections
import json
import os
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
FLEET = os.path.join(HERE, "..", "loom-skills", "fleet")
import sys
sys.path.insert(0, FLEET)
import gguf_stub  # noqa: E402

m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
IX = pickle.load(open(os.path.join(HERE, "index.pkl"), "rb"))
tpl, chat, ctl = {}, {}, {}
for slug, e in m.items():
    f = next((f for f in e["files"].values() if "mmproj" not in f["path"].lower()), None)
    d = gguf_stub.load(os.path.join(FLEET, f["dump"]))
    kv = {x["key"]: x for x in d["kv"]}
    t = kv.get("tokenizer.chat_template")
    tpl[slug] = (t or {}).get("blob") or (t or {}).get("raw")
    chat[slug] = json.dumps((IX["pkgs"].get(slug, {}).get("cfg") or {}).get("chat"), sort_keys=True)
    ctl[slug] = frozenset(b["l0"] for b in IX["blocks"] if b["pkg"] == slug and b["file"] == "program/control.loom")
own_t = collections.Counter(tpl.values())
own_c = collections.Counter(chat.values())
n = len(m)
t_hit = sum(own_t[tpl[s]] > 1 for s in m)
c_hit = sum(own_c[chat[s]] > 1 for s in m)
ctl_hit = sum(any(ctl[s] == ctl[o] for o in m if o != s) for s in m)
print(f"{n} models: chat template identical to another model's: {t_hit} ({100 * t_hit / n:.0f}%); "
      f"reviewed chat block identical: {c_hit} ({100 * c_hit / n:.0f}%); control.loom identical: {ctl_hit} ({100 * ctl_hit / n:.0f}%)")
print(f"distinct templates {len(own_t)}, distinct chat blocks {len(own_c)}, "
      f"call formats {collections.Counter(json.loads(c).get('call_format') if c != 'null' else None for c in chat.values()).most_common()}")
