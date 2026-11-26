"""Derives the control program's "chat" block from a model's Jinja chat template.

The template is rendered on probe conversations and the pieces the control
program needs are cut out of the output: role prefixes/suffix, generation
prompts with thinking on/off, the default system prompt, per-reasoning_effort
instructions that open the system block with thinking on (Qwen3.8), the tools block and
its order relative to the system message, the tool-call format and separators,
tool-response framing, how reasoning appears in history, and content trimming.
`verify()` then re-renders a set of conversations the way control.loom will
(`simulate()`) and compares them with the template, so mismatches show up
before anything runs on the GPU.

usage: python chat_probe.py TEMPLATE_SOURCE [OUT.json]
       python chat_probe.py TEMPLATE_SOURCE --verify cfg.json   (a hand-filled chat block: verify only;
                         with a kit's own chat_probe.py for formats this one can't simulate)
  TEMPLATE_SOURCE: a .gguf (tokenizer.chat_template), a tokenizer_config.json, or a .jinja file
  (inspect_gguf.py calls derive() + verify() for you)
"""
import datetime
import json
import re
import sys

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"]}}},
    {"type": "function", "function": {"name": "search", "description": "Search the web.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]
CALL1 = {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}
CALL2 = {"name": "search", "arguments": {"query": "louvre hours"}}


from jinja2 import nodes as _nodes
from jinja2.ext import Extension as _Extension


class GenerationTag(_Extension):
    """transformers' {% generation %}...{% endgeneration %} (assistant mask marker): renders its body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return _nodes.Scope(body).set_lineno(lineno)


class ProbeError(Exception):
    pass


def environment():
    def raise_exception(message):
        raise ProbeError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", GenerationTag])
    # Same as transformers' chat-template environment.
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: CLOCK.strftime(fmt)
    # llama.cpp's default replaces None too (message.get('name') | default('unknown')), unlike jinja2's.
    env.filters["default"] = env.filters["d"] = default
    return env


def default(value, default_value="", boolean=False):
    if (not value) if boolean else (value is None or isinstance(value, jinja2.Undefined)):
        return default_value
    return value


# strftime_now's clock. llama.cpp's server renders the request's local date (Llama 3.2: "Today Date: <today>" in
# every system block), which a control program, rendering without a clock, cannot: Loom renders this fixed date,
# the Llama 3.x templates' own date when no clock is given ("26 Jul 2024"), so the chat block is deterministic and
# every package prints the same prompt on every day.
CLOCK = datetime.datetime(2024, 7, 26)


def load_template(source):
    if source.endswith(".gguf"):
        import gguf_file
        return gguf_file.read(source).get("tokenizer.chat_template", "")
    if source.endswith(".json"):
        t = json.load(open(source, encoding="utf-8")).get("chat_template", "")
        if isinstance(t, list):  # named templates: take "default"
            t = {x["name"]: x["template"] for x in t}.get("default", "")
        return t
    return open(source, encoding="utf-8").read()


class Template:
    def __init__(self, text, bos="", eos="", drop_system=False):
        self.t = environment().from_string(text)
        self.bos, self.eos = bos, eos
        self.drop_system = drop_system   # render as if a leading system message were absent (system_last_user)
        # llama.cpp's typed-content normalization: a template that reads content only as a list of parts (SmolVLM2)
        # is given every string content as [{"type": "text", "text": content}].
        self.typed_content = False
        try:
            needle = "<Content Needle>"
            if needle not in self.raw([{"role": "user", "content": needle}]):
                self.typed_content = needle in self.raw(typed([{"role": "user", "content": needle}]))
        except (ProbeError, TypeError, jinja2.TemplateError):
            pass
        # llama.cpp's system-role polyfill: a template that refuses or drops a system message (Mistral v0.2/v0.3:
        # "roles must alternate") is given its text, a newline, then the next user message's text as that message.
        self.merge_system = False
        try:
            needle = "<System Needle>"
            self.merge_system = needle not in self.render([{"role": "system", "content": needle},
                                                           {"role": "user", "content": "Hey"}])
        except ProbeError:
            self.merge_system = True

    def raw(self, messages, tools=None, gen=False, **kw):
        if self.drop_system and messages and messages[0]["role"] == "system":
            messages = messages[1:]
        return self.t.render(messages=messages, tools=tools, add_generation_prompt=gen,
                             bos_token=self.bos, eos_token=self.eos, **kw)

    def render(self, messages, tools=None, gen=False, **kw):
        messages = merge_system(messages) if self.merge_system else messages
        return self.raw(typed(messages) if self.typed_content else messages, tools, gen, **kw)


def typed(messages):
    return [{**m, "content": [{"type": "text", "text": m["content"]}]} if isinstance(m.get("content"), str) else m
            for m in messages]


def merge_system(messages):
    """llama.cpp's polyfill (as Template.merge_system): a leading system message followed by a user message becomes
    that user message, its text after the system text and a newline. Others reach the template (which refuses them
    in llama.cpp too)."""
    if len(messages) > 1 and messages[0]["role"] == "system" and messages[1]["role"] == "user":
        return [{**messages[1], "content": messages[0]["content"] + "\n" + messages[1]["content"]}] + messages[2:]
    return messages


def calls_msg(content, calls, reasoning=None):
    m = {"role": "assistant", "content": content,
         "tool_calls": [{"id": f"call_{i}", "type": "function", "function": c} for i, c in enumerate(calls)]}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def between(text, a, b, start=0):
    i = text.find(a, start)
    j = text.find(b, i + len(a)) if i >= 0 else -1
    if j < 0:
        raise ProbeError(f"{b if i >= 0 else a!r} not found{' after ' + repr(a) if i >= 0 else ''} in the render: {text[:160]!r}")
    return text[i + len(a):j]


# loom-serve's reasoning effort levels (chat_reasoning's efforts bitmap bit / default value).
EFFORT_LEVELS = {"none": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6}


def reasoning_heads(T):
    """The text before the first user message for each reasoning_effort the template accepts (thinking on),
    plus the default ("") and thinking off; None when the template ignores reasoning_effort."""
    user1 = [{"role": "user", "content": "USERPROBE1"}]
    head = lambda **kw: (lambda r: r[:r.index("USERPROBE1")])(T.render(user1, **kw))
    heads = {}
    for e in EFFORT_LEVELS:
        try:
            heads[e] = head(enable_thinking=True, reasoning_effort=e)
        except ProbeError:   # Qwen3.8 raises on efforts it does not support
            pass
    if len(set(heads.values())) < 2:
        return None
    heads[""], heads["off"] = head(enable_thinking=True), head(enable_thinking=False)
    return heads


def reasoning_instructions(T, chat, heads, notes):
    """Cuts the per-effort instruction prefix out of the system block. Model (control.loom @chat_begin):
    with thinking on, the system block's body (tools text and/or system message, or the default system
    prompt) becomes INSTRUCTIONS + reasoning_separator + body; INSTRUCTIONS alone when the body is empty;
    no instructions (and no change) with thinking off or an effort whose text is empty."""
    bos, prefix, suffix, user_prefix = chat["bos"], chat["system_prefix"], sys_suffix(chat), chat["user_prefix"]

    def body(h):
        h = h[len(bos):] if bos and h.startswith(bos) else h
        if not h.endswith(user_prefix):
            raise ProbeError(f"reasoning instructions: unexpected head {h!r}")
        h = h[:len(h) - len(user_prefix)]
        if not h:
            return ""
        if not (h.startswith(prefix) and h.endswith(suffix)):
            raise ProbeError(f"reasoning instructions are not rendered in a system block: {h!r}")
        return h[len(prefix):len(h) - len(suffix)]

    default = chat["default_system"]
    if body(heads["off"]) != default:
        raise ProbeError(f"thinking off leaves the system block as {body(heads['off'])!r}, not {default!r}")
    bodies = {e: body(h) for e, h in heads.items() if e not in ("", "off", "none")}
    if "none" in heads and body(heads["none"]) != default:
        notes.append("template accepts reasoning_effort=none with thinking on; Loom turns thinking off for it")
    # Separator: from a system message after the instructions of an effort that has some.
    effort = next((e for e, b in bodies.items() if b != default), None)
    if effort is None:
        raise ProbeError("reasoning_effort changes the prompt outside the system block (not modeled)")
    r = T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"}],
                 enable_thinking=True, reasoning_effort=effort)
    lead = r[:r.index("SYSPROBE")]
    lead = lead[len(bos):] if bos and lead.startswith(bos) else lead
    if not lead.startswith(prefix):
        raise ProbeError(f"reasoning instructions and the system message are not one system block: {lead!r}")
    lead = lead[len(prefix):]
    instr = bodies[effort] if not default else lead.rstrip()
    if not lead.startswith(instr):
        raise ProbeError(f"reasoning instructions differ when a system message follows: {lead!r}")
    separator = lead[len(instr):]
    join = lambda i, b: i + separator + b if i and b else i or b
    table = {}
    for e, b in bodies.items():
        if b == default:
            table[e] = ""
        elif default and b.endswith(separator + default):
            table[e] = b[:len(b) - len(separator + default)]
        elif not default:
            table[e] = b
        else:
            raise ProbeError(f"reasoning instructions for {e!r} do not prefix the default system prompt: {b!r}")
        if join(table[e], default) != b:
            raise ProbeError(f"reasoning instructions for {e!r} do not compose as modeled: {b!r}")
    matches = [e for e in table if heads[e] == heads[""]]
    if not matches:
        raise ProbeError("the default reasoning effort is none of " + ", ".join(table))
    chat["reasoning_instructions"] = table
    chat["reasoning_effort_default"] = max(matches, key=EFFORT_LEVELS.get)
    chat["reasoning_separator"] = separator
    notes.append(f"template prepends reasoning instructions per reasoning_effort ({', '.join(table)}; default "
                 f"{chat['reasoning_effort_default']}) to the system block with thinking on")


def system_lead(T, chat, default, bos, kw0, notes):
    """Templates whose first system block always opens with the default system prompt and append the request's first
    system message (Spark-X2.5: '<|System|>\nyou are a helpful assistant.' + '\n\n' + SYS, the tools block in between).
    Sets system_lead (that prompt), system_lead_separator (before the system message without tools), and
    system_prefix from a later system message. A template that prints its BOS token before every message (the same
    one-turn tag) gets bos "" and the token kept in the prefixes."""
    suffix = chat["suffix"]
    r2 = T.render([{"role": "user", "content": "USERPROBE1"}, {"role": "system", "content": "SYSPROBE2"}], **kw0)
    later = between(r2, "USERPROBE1" + suffix, "SYSPROBE2") if "USERPROBE1" + suffix in r2 else None
    b = bos if bos and later is not None and later.startswith(bos) and chat["user_prefix"].startswith(bos) else ""
    blk, probe = b + default[:len(default) - len(suffix)], b + chat["system_prefix"]
    if not (later and default.endswith(suffix) and blk.startswith(later) and probe.startswith(blk)):
        raise ProbeError(f"default system block has an unexpected shape: {default!r}")
    if b:
        chat["bos"] = ""
        notes.append(f"the template prints {bos!r} before every message: part of each role prefix (bos '')")
    chat["system_prefix"], chat["default_system"] = later, ""
    chat["system_lead"], chat["system_lead_separator"] = blk[len(later):], probe[len(blk):]
    notes.append(f"every first system block opens with the default system prompt {chat['system_lead'][:60]!r}; a system "
                 f"message follows it after {chat['system_lead_separator']!r} (system_lead)")


def lead_instructions(chat, heads, notes):
    """Per-effort reasoning instructions appended to the system lead with thinking on (Spark-X2.6:
    default_system + '\n`thinking_effort` ... `thinking_effort=high`.'); chat.reasoning_after_lead."""
    prefix, suffix, lead = chat["system_prefix"], sys_suffix(chat), chat["system_lead"]
    def body(h):
        h = h[len(chat["bos"]):] if chat["bos"] and h.startswith(chat["bos"]) else h
        cut = suffix + chat["user_prefix"]
        if not (h.startswith(prefix + lead) and h.endswith(cut)):
            raise ProbeError(f"reasoning instructions: unexpected head {h!r}")
        return h[len(prefix) + len(lead):len(h) - len(cut)]
    if body(heads["off"]):
        raise ProbeError(f"thinking off changes the default system prompt: {body(heads['off'])!r}")
    table = {e: body(h) for e, h in heads.items() if e not in ("", "off", "none")}
    matches = [e for e in table if heads[e] == heads[""]]
    if not matches:
        raise ProbeError("the default reasoning effort is none of " + ", ".join(table))
    chat["reasoning_instructions"], chat["reasoning_separator"], chat["reasoning_after_lead"] = table, "", True
    chat["reasoning_effort_default"] = max(matches, key=EFFORT_LEVELS.get)
    notes.append(f"template appends reasoning instructions per reasoning_effort ({', '.join(table)}; default "
                 f"{chat['reasoning_effort_default']}) to the default system prompt with thinking on")


# A template that ignores tools: no tool declarations, calls or results (call_format "none"; build.py makes
# control.loom ignore a request's tools and never parse calls). call_marker keeps build.py's default: output_next
# ends content at the marker, and an empty one would end it at once.
CHAT_ONLY = {"tools_prefix": "", "tools_suffix": "", "tool_line_prefix": "", "tool_separator": "",
             "tools_system_separator": "", "tools_after_system": True, "tools_function_only": True,
             "call_format": "none", "calls_open": "", "calls_close": "", "call_end": "", "call_marker": "<tool_call>",
             "content_call_separator": "", "call_separator": "", "tool_turn_prefix": "", "tool_item_prefix": "",
             "tool_item_suffix": "", "tool_turn_suffix": ""}


def sys_suffix(chat):
    """What closes a system block (chat.system_suffix when the template closes each role with its own tag)."""
    return chat.get("system_suffix", chat["suffix"])


def asst_suffix(chat):
    """What closes an assistant turn (chat.assistant_suffix when the template closes each role with its own tag)."""
    return chat.get("assistant_suffix", chat["suffix"])


def system_in_user(T, chat, r, gap, bos, kw0, notes):
    """Templates with no system turn that print the first system message inside the first user turn, before its
    text (Gemma 3: '<start_of_turn>user\\n' + system + '\\n\\n' + user text): chat["system_in_user"] is the separator
    after the system text, chat["system_in_user_trim"] whether that text is trimmed like other content. Returns the
    plain conversation's rendering (no system message, BOS cut), from which derive() reads the other prefixes."""
    plain = T.render([{"role": "user", "content": "USERPROBE1"}, {"role": "assistant", "content": "ASSTPROBE1"},
                      {"role": "user", "content": "USERPROBE2"}], **kw0)
    plain = plain[len(bos):] if bos and plain.startswith(bos) else plain
    user_prefix = plain[:plain.index("USERPROBE1")]
    if not gap or r != user_prefix + "SYSPROBE" + gap + plain[len(user_prefix):]:
        raise ProbeError(f"system message is not closed by the user suffix {chat['suffix']!r}: {gap!r}")
    spaced = T.render([{"role": "system", "content": " SYSPROBE \n"}, {"role": "user", "content": "USERPROBE1"}], **kw0)
    chat["user_prefix"], chat["system_in_user"] = user_prefix, gap
    chat["system_in_user_trim"] = " SYSPROBE \n" + gap not in spaced
    if T.merge_system and chat["system_in_user_trim"]:
        # llama.cpp's polyfill made one message of both, trimmed as one text (Gemma 2): Loom trims each part, which
        # differs only in whitespace closing the system text or opening the user text
        notes.append("the template trims llama.cpp's merged system + user message as one text: Loom trims the system and "
                     "user parts separately (whitespace between them is dropped)")
    # a later system message (no system turn to model it on): rendered as a turn of that role
    chat["system_prefix"] = user_prefix.replace("user", "system", 1)
    return plain


def common_tail(*ss):
    n = 0
    while all(len(s) > n for s in ss) and len({s[len(s) - n - 1] for s in ss}) == 1:
        n += 1
    return ss[0][len(ss[0]) - n:]


def split_user_prefix(T, chat, r, gap, single, bos, kw0):
    """The user prefix when the system message closes with its own text (Mistral: '[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]'
    then '[INST]'): the first user turn's head when the system-to-user gap ends with it, else what that gap, the
    assistant-to-user gap and the head (after a default system block) end with in common. None unless the rest of the
    conversation renders as without a system message and the head is that prefix after nothing or a closed block."""
    head = single[:single.index("USERPROBE1")]
    head = head[len(bos):] if bos and head.startswith(bos) else head
    after = between(r, "ASSTPROBE1", "USERPROBE2")
    up = head if gap.endswith(head) else common_tail(gap, after, head) if gap != after else None
    if up is None:
        return None
    lead, closing = head[:len(head) - len(up)], gap[:len(gap) - len(up)]
    if lead and not (lead.startswith(chat["system_prefix"]) and lead.endswith(closing)) or not after.endswith(up):
        return None
    plain = T.render([{"role": "user", "content": "USERPROBE1"}, {"role": "assistant", "content": "ASSTPROBE1"},
                      {"role": "user", "content": "USERPROBE2"}], **kw0)
    if r[r.index("USERPROBE1") - len(up):] != plain[plain.index("USERPROBE1") - len(up):]:
        return None
    return up


def role_suffixes(T, chat, r, gap, up, single, kw0, notes):
    """System and assistant turns that close with their own text before the user prefix UP (system_suffix,
    assistant_suffix, present only when they differ from the user suffix). A template that prints the assistant
    header after the last message without the generation prompt too (Yi, some Llama 3.1 and Phi-3 finetunes) put it
    in the user suffix read from a plain render: the suffix is then the system or assistant closing it starts with,
    and the header is read as the generation prompt. Returns whether that is the case."""
    closing = gap[:len(gap) - len(up)]
    after = between(r, "ASSTPROBE1", "USERPROBE2")
    asst = after[:len(after) - len(up)]
    cands = [s for s in (closing, asst) if s and s != chat["suffix"] and chat["suffix"].startswith(s)]
    forced = bool(cands) and T.render([{"role": "user", "content": "USERPROBE1"}], gen=True, **kw0) == single
    if forced:
        chat["suffix"] = max(cands, key=len)
        notes.append(f"the template prints the assistant header without the generation prompt too: user suffix "
                     f"{chat['suffix']!r}, the header read as the generation prompt")
    chat["user_prefix"] = up
    if closing != chat["suffix"]:
        chat["system_suffix"] = closing
        notes.append(f"system messages close with {closing!r} (system_suffix)")
    if asst != chat["suffix"]:
        chat["assistant_suffix"] = asst
        notes.append(f"assistant turns close with {asst!r} (assistant_suffix)")
    return forced


def literal_lead(text):
    """The literal text a template opens with before its first tag (GLM-4-0414: '[gMASK]<sop>'), whitespace a
    stripping tag ('{%-') removes left out."""
    i = min([j for j in (text.find("{{"), text.find("{%"), text.find("{#")) if j >= 0] or [len(text)])
    return text[:i].rstrip() if text[i:i + 3] in ("{%-", "{{-", "{#-") else text[:i]


def reads_messages(template_text):
    """Whether TEMPLATE_TEXT is a chat template at all: Jinja that reads `messages` (a GGUF may carry a plain-text prompt
    format with placeholders instead: '<im_start>system\\n{system_message}...')."""
    import jinja2.meta
    try:
        return "messages" in jinja2.meta.find_undeclared_variables(environment().parse(template_text))
    except jinja2.TemplateError:
        return False


def derive(template_text, bos="", eos=""):
    if not reads_messages(template_text):
        raise ProbeError("the chat template never reads the messages (not a Jinja chat template): " + repr(template_text[:80]))
    if is_harmony(template_text):
        return harmony_chat(template_text, bos, eos)
    if is_inkling(template_text):
        return inkling_chat(Template(template_text, bos, eos)), [
            "Inkling message format: the model writes its own turn headers; the generation prompt prefills "
            "'<|message_model|><|content_thinking|>' (deliberate), the thinking-effort message follows the system message; chat-only"]
    chat, notes = derive_lead(template_text, bos, eos, system_last_user(template_text, bos, eos))
    if not chat.get("terminal") and eos:
        # No text closes an assistant turn (GLM-4-0414): the model ends it with its EOS token, the terminal marker.
        chat["terminal"] = eos
        notes.append(f"assistant turns have no closing text: the EOS {eos!r} is the terminal marker")
    return chat, notes


def system_last_user(template_text, bos="", eos=""):
    """The text between the system message and the user message's when the template prints the first system message at
    the start of the last user message (Mistral v3 / Tekken: '[INST]' + SYS + '\\n\\n' + TEXT + '[/INST]', wherever the
    last user message is), else None: a render with the system message equals the render without it whose last user
    message opens with SYS + that text."""
    T = Template(template_text, bos, eos)
    sys_m, u1, a1 = ({"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"},
                     {"role": "assistant", "content": "ASSTPROBE1"})
    try:
        r = T.raw([sys_m, u1, a1, {"role": "user", "content": "USERPROBE2"}])
        if not ("ASSTPROBE1" in r and "SYSPROBE" in r[r.index("ASSTPROBE1"):] and "USERPROBE2" in r[r.index("SYSPROBE"):]):
            return None
        sep = between(r, "SYSPROBE", "USERPROBE2")
        moved = lambda *m, last: T.raw(list(m) + [{"role": "user", "content": "SYSPROBE" + sep + last}])
        if r == moved(u1, a1, last="USERPROBE2") and T.raw([sys_m, u1]) == moved(last="USERPROBE1"):
            return sep
    except (ProbeError, TypeError, jinja2.TemplateError):
        pass
    return None


def derive_lead(template_text, bos="", eos="", last_user=None):
    """derive_with(), or, when that fails or does not verify, the same with the template's literal lead as the bos: a
    template that prints fixed text once at the start of every prompt (GLM-4-0414's '[gMASK]<sop>', Phi-4-reasoning's
    fixed system block, neither the GGUF's BOS token) reads as a malformed default system block. LAST_USER: the
    separator system_last_user() found."""
    if last_user is not None:
        return derive_last_user(template_text, bos, eos, last_user)
    try:
        chat, notes, err = *derive_with(template_text, bos, eos), None
    except (ProbeError, ValueError) as e:
        chat, notes, err = None, None, e
    lead = literal_lead(template_text)
    if not lead or lead == bos:
        if err:
            raise err
        return chat, notes
    if chat is not None and verifies(template_text, chat, bos, eos):
        return chat, notes
    try:
        lead_chat, lead_notes = derive_with(template_text, lead, eos, bos_token=bos)
    except (ProbeError, ValueError):
        lead_chat = None
    if lead_chat is None or lead_chat["bos"] != lead or chat is not None and not verifies(template_text, lead_chat, bos, eos):
        if err:
            raise err
        return chat, notes
    lead_notes.insert(0, f"every prompt opens with the template's literal {lead!r}: emitted as bos")
    return lead_chat, lead_notes


def derive_last_user(template_text, bos, eos, separator):
    """derive_with() for a template that prints the system message in the last user turn (system_last_user): the block
    of the conversation without the system message (which then reads as llama.cpp's merge polyfill, dropped here),
    plus system_in_last_user, SEPARATOR (templates/control_last_user.loom)."""
    chat, notes = derive_with(template_text, bos, eos, drop_system=True)
    chat.pop("system_in_user", None)
    chat.pop("system_in_user_trim", None)
    chat["system_in_last_user"] = separator
    notes = [n for n in notes if "system_in_user" not in n]
    notes.append(f"the system message opens the last user message, then {separator!r} (system_in_last_user)")
    return chat, notes


def verifies(template_text, chat, bos, eos):
    try:
        return all(ok is not False for _, ok, _ in verify(template_text, chat, bos, eos))
    except Exception:  # noqa: BLE001
        return False


def user_think_off_marker(T, chat, notes):
    """GLM-4.5/4.6: with thinking off every user message ends with a fixed marker ('/nothink'), unless its text already
    does. Sets chat["user_think_off_marker"] when renders of one and two user turns show exactly that."""
    def tail(text, **kw):
        r = T.render([{"role": "user", "content": text}], **kw)
        return r[r.index(text) + len(text):]
    on, off = tail("USERPROBE1", enable_thinking=True), tail("USERPROBE1", enable_thinking=False)
    if on == off or not off.endswith(on) or not on.startswith(chat["suffix"]):
        return
    marker = off[:len(off) - len(on)]
    turns = lambda **kw: T.render([{"role": "user", "content": "USERPROBE1"}, {"role": "assistant", "content": "ASSTPROBE1"},
                                   {"role": "user", "content": "USERPROBE2"}], **kw)
    marked = turns(enable_thinking=True).replace("USERPROBE1", "USERPROBE1" + marker).replace("USERPROBE2", "USERPROBE2" + marker)
    if marker.strip() != marker or tail("USERPROBE1" + marker, enable_thinking=False) != on or turns(enable_thinking=False) != marked:
        return
    chat["user_think_off_marker"] = marker
    notes.append(f"with thinking off every user message ends with {marker!r} (user_think_off_marker)")


def derive_with(template_text, bos="", eos="", bos_token=None, drop_system=False):
    """derive() with BOS text BOS (the template's bos_token: BOS_TOKEN when given); DROP_SYSTEM: Template's."""
    T = Template(template_text, bos if bos_token is None else bos_token, eos, drop_system)
    if "<|turn>" in template_text and "<|tool_call>call:" in template_text:
        return derive_gemma4(T, bos)
    notes = []
    chat = {}
    # BOS: emitted by the control program at the very start when the template prints it.
    # Decided with a sentinel: a GGUF whose bos id is the template's own role tag (MiniCPM-V: <|im_start|>) starts every
    # render with that text although the template never prints bos_token.
    sentinel = Template(template_text, "BOSPROBE", eos, drop_system)
    first = sentinel.render([{"role": "user", "content": "USERPROBE1"}])
    # ... but a template that prints the BOS text itself, once, at the start (Laguna: '〈|EOS|〉') does print it.
    turns = sentinel.render([{"role": "user", "content": "USERPROBE1"}, {"role": "assistant", "content": "ASSTPROBE1"},
                             {"role": "user", "content": "USERPROBE2"}])
    printed = (first.startswith("BOSPROBE") and bos_token is None) or bool(bos) and first.startswith(bos) and turns.count(bos) == 1
    chat["bos"] = bos = bos if bos and printed else ""
    # Reasoning instructions (Qwen3.8: "Reasoning effort is set to xhigh. ..." per reasoning_effort, only
    # with thinking on): the system-block probes below render with thinking off (kw0), where they vanish.
    efforts = reasoning_heads(T)
    kw0 = {"enable_thinking": False} if efforts else {}
    # Prefixes and suffix: an assistant turn before the last user query renders plainly.
    r = T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"},
                  {"role": "assistant", "content": "ASSTPROBE1"}, {"role": "user", "content": "USERPROBE2"}], **kw0)
    if r.startswith(bos) and bos:
        r = r[len(bos):]
    chat["system_prefix"] = r[:r.index("SYSPROBE")]
    single = T.render([{"role": "user", "content": "USERPROBE1"}], **kw0)
    # A template that prints EOS in place of the generation prompt (Phi-3.5: '{% else %}{{ eos_token }}') ends a
    # render without the prompt with it: read the suffix without it, and the generation prompt after the suffix.
    forced = bool(eos) and single.endswith(eos) and not T.render([{"role": "user", "content": "USERPROBE1"}],
                                                                 gen=True, **kw0).startswith(single)
    if forced:
        single = single[:len(single) - len(eos)]
        notes.append(f"the template prints {eos!r} in place of the generation prompt: not part of the user suffix")
    chat["suffix"] = single[single.index("USERPROBE1") + len("USERPROBE1"):]
    gap = between(r, "SYSPROBE", "USERPROBE1")
    head = single[:single.index("USERPROBE1")]
    head = head[len(bos):] if bos and head.startswith(bos) else head
    rest = head[len(chat["system_prefix"]):] if head.startswith(chat["system_prefix"]) else ""
    if not gap.startswith(chat["suffix"]) and chat["suffix"] in rest and len(gap) > len(rest) and gap.endswith(rest):
        # A default system prompt that always closes the first system block, after the system message (Qwythos:
        # SYS + '\n\n' + 'You are Qwythos, ...'): system_lead with system_lead_after.
        lead = rest[:rest.index(chat["suffix"])]
        chat["system_lead"], chat["system_lead_after"] = lead, True
        chat["system_lead_separator"] = gap[:len(gap) - len(rest)]
        chat["user_prefix"] = rest[len(lead) + len(chat["suffix"]):]
        notes.append(f"every first system block closes with the default system prompt {lead[:60]!r}; a system message "
                     f"precedes it before {chat['system_lead_separator']!r} (system_lead_after)")
    elif not gap.startswith(chat["suffix"]):
        # Per-role closing tags (Laguna: '<system>..</system>\n', '<user>..</user>\n', '<assistant>..</assistant>\n'):
        # the user suffix with the role's name (system_suffix / assistant_suffix, present only when they differ).
        cand = chat["suffix"].replace("user", "system")
        if "user" in chat["suffix"] and gap.startswith(cand):
            chat["system_suffix"] = cand
            notes.append(f"system messages close with {cand!r} (system_suffix)")
            chat["user_prefix"] = gap[len(cand):]
        elif (up := split_user_prefix(T, chat, r, gap, single, bos, kw0)) is not None:
            forced = role_suffixes(T, chat, r, gap, up, single, kw0, notes) or forced
        else:
            r = system_in_user(T, chat, r, gap, bos, kw0, notes)   # raises when it is not that shape either
    else:
        chat["user_prefix"] = gap[len(chat["suffix"]):]
    gap = between(r, "USERPROBE1", "ASSTPROBE1")
    chat["assistant_prefix"] = gap[len(chat["suffix"]):]
    gap = between(r, "ASSTPROBE1", "USERPROBE2")
    if gap != chat["suffix"] + chat["user_prefix"] and "assistant_suffix" not in chat:
        cand = chat["suffix"].replace("user", "assistant")
        if not ("user" in chat["suffix"] and gap == cand + chat["user_prefix"]):
            # an assistant turn closed by other text (DeepSeek V2, OLMoE: EOS)
            cand = gap[:len(gap) - len(chat["user_prefix"])] if gap.endswith(chat["user_prefix"]) else None
        if cand is not None:
            chat["assistant_suffix"] = cand
            notes.append(f"assistant turns close with {cand!r} (assistant_suffix)")
    head = single[:single.index("USERPROBE1")]
    if head.startswith(bos) and bos:
        head = head[len(bos):]
    default = head[:len(head) - len(chat["user_prefix"])] if head.endswith(chat["user_prefix"]) else ""
    # A system block the template always prints, opening with fixed text before the system message (Llama 3:
    # "Cutting Knowledge Date: ...\nToday Date: ...\n\n"): the role prefix is the user prefix's spelling, the rest
    # system_preamble. Present only then.
    role_prefix = chat["user_prefix"].replace("user", "system")
    if role_prefix != chat["user_prefix"] and chat["system_prefix"] != role_prefix and chat["system_prefix"].startswith(role_prefix) \
            and default.startswith(chat["system_prefix"]):
        chat["system_preamble"] = chat["system_prefix"][len(role_prefix):]
        chat["system_prefix"] = role_prefix
        notes.append(f"the system block is always printed and opens with {chat['system_preamble'][:60]!r}...")
    elif default and default == chat["system_prefix"] + sys_suffix(chat):
        chat["system_preamble"] = ""
        notes.append("the system block is always printed, empty without a system message (system_preamble '')")
    if chat.get("system_lead_after"):
        chat["default_system"] = ""
        if efforts:
            raise ProbeError("reasoning instructions with a default system prompt after the system message (not modeled)")
    elif default and "system_preamble" not in chat and not (default.startswith(chat["system_prefix"]) and default.endswith(sys_suffix(chat))):
        system_lead(T, chat, default, bos, kw0, notes)   # raises when it is not that shape either
        bos = chat["bos"]
    elif default:
        lead = chat["system_prefix"] + chat.get("system_preamble", "")
        if not (default.startswith(lead) and default.endswith(sys_suffix(chat))):
            if "system_preamble" in chat:
                raise ProbeError(f"default system block has an unexpected shape: {default!r}")
            system_lead(T, chat, default, bos, kw0, notes)   # raises when it is not that shape either
            bos = chat["bos"]
        else:
            chat["default_system"] = default[len(lead):len(default) - len(sys_suffix(chat))]
            if chat["default_system"]:
                notes.append(f"template inserts a default system prompt: {chat['default_system'][:60]!r}...")
    else:
        chat["default_system"] = ""
    if efforts and chat.get("system_lead"):
        lead_instructions(chat, efforts, notes)
    elif efforts:
        reasoning_instructions(T, chat, efforts, notes)
    trimmed = T.render([{"role": "user", "content": "  USERPROBE1 \n"}], **kw0)
    chat["trim_content"] = "  USERPROBE1" not in trimmed
    # Generation prompts and thinking (each relative to the same render without the prompt: with
    # reasoning instructions the system block depends on enable_thinking too).
    user1 = [{"role": "user", "content": "USERPROBE1"}]
    def gen(**kw):
        full = T.render(user1, gen=True, **kw)
        if forced:   # the template prints the assistant header without the prompt too: read it after the user suffix
            return full[full.index("USERPROBE1") + len("USERPROBE1") + len(chat["suffix"]):]
        return full[len(T.render(user1, **kw)):]
    g_default, g_on, g_off = gen(), gen(enable_thinking=True), gen(enable_thinking=False)
    if g_on != g_off:
        user_think_off_marker(T, chat, notes)
    # Reasoning in history (agent loop: assistant after the last user query, followed by a tool result).
    agent = lambda m, **kw: T.render([{"role": "user", "content": "USERPROBE1"}, m,
                                      {"role": "tool", "tool_call_id": "call_0", "content": "TOOLPROBE1"}], tools=TOOLS, **kw)
    try:
        with_r = agent(calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"))
    except ProbeError:   # a template that refuses tool turns (Gemma 3: roles must alternate): the assistant turn alone
        agent = lambda m, **kw: T.render([{"role": "user", "content": "USERPROBE1"}, m], tools=TOOLS, **kw)
        try:
            with_r = agent(calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"))
        except ProbeError:   # ... or the probe's calls (Mistral 3.2: call ids of 9+ alphanumerics): without them
            agent = lambda m, **kw: T.render([{"role": "user", "content": "USERPROBE1"},
                                              {k: v for k, v in m.items() if k != "tool_calls"}], tools=TOOLS, **kw)
            with_r = agent(calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"))
    # Templates that show reasoning in history only with thinking on (Laguna: '<think>R</think>' in every assistant
    # turn with enable_thinking, a bare '</think>' without it, and thinking off by default): read the reasoning
    # framing from the thinking-on render; history_think_off below says what a turn renders with thinking off.
    hist_kw = {}
    if "REASONPROBE" not in with_r and g_on != g_off and "REASONPROBE" in agent(
            calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"), enable_thinking=True):
        hist_kw = {"enable_thinking": True}
        with_r = agent(calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"), **hist_kw)
    without_r = agent(calls_msg("ASSTPROBE1", [CALL1], reasoning=""), **hist_kw)
    # Templates that keep reasoning in every assistant turn (preserve_thinking: Qwen3.6, Qwen3.8) render
    # an empty think block in the plain turn above, which then is not part of the assistant prefix.
    guess = chat["user_prefix"].replace("user", "assistant")
    # A template that drops an assistant turn's content when it has tool calls (Llama 3) shows no reasoning here.
    shown = "ASSTPROBE1" in with_r
    if shown and guess != chat["user_prefix"] and chat["assistant_prefix"].startswith(guess) and chat["assistant_prefix"] != guess:
        rest, mid_r, lead = chat["assistant_prefix"][len(guess):], between(with_r, "USERPROBE1", "ASSTPROBE1"), chat["suffix"] + guess
        if "REASONPROBE" in mid_r and mid_r.startswith(lead):
            opened, closed = mid_r[len(lead):mid_r.index("REASONPROBE")], mid_r[mid_r.index("REASONPROBE") + len("REASONPROBE"):]
            if opened + closed == rest:
                chat["assistant_prefix"] = guess
                notes.append(f"every assistant turn renders its (possibly empty) think block: assistant prefix {guess!r}")
            elif "".join(rest.split()) == "".join((opened + closed).split()):
                chat["assistant_prefix"], chat["think_empty"] = guess, rest
                notes.append(f"every assistant turn renders its think block, an empty one as {rest!r} (think_empty)")
    mid_r = between(with_r, "USERPROBE1", "ASSTPROBE1") if shown else ""
    if "REASONPROBE" in mid_r and chat["assistant_prefix"] not in mid_r[:mid_r.index("REASONPROBE")]:
        # A turn without reasoning renders a bare think close (Spark-X2.5: "<|Bot|></think>"), so the plain turn above put
        # it in the assistant prefix: cut it back out (history_think "close" below).
        closed = mid_r[mid_r.index("REASONPROBE") + len("REASONPROBE"):]
        cand = chat["assistant_prefix"][:len(chat["assistant_prefix"]) - len(closed)]
        if closed and chat["assistant_prefix"].endswith(closed) and mid_r.startswith(chat["suffix"] + cand):
            chat["assistant_prefix"] = cand
            notes.append(f"an assistant turn without reasoning renders only {closed!r}: assistant prefix {cand!r}")
    if "REASONPROBE" in mid_r:
        pre = mid_r[:mid_r.index("REASONPROBE")]
        cut = pre.index(chat["assistant_prefix"]) + len(chat["assistant_prefix"]) if chat["assistant_prefix"] in pre else None
        if cut is None:
            raise ProbeError(f"assistant prefix {chat['assistant_prefix']!r} not found before reasoning: {mid_r!r}")
        chat["think_open"] = pre[cut:]
        chat["think_close"] = mid_r[mid_r.index("REASONPROBE") + len("REASONPROBE"):]
        mid_n = between(without_r, "USERPROBE1", "ASSTPROBE1")
        empty_block = mid_n[mid_n.index(chat["assistant_prefix"]) + len(chat["assistant_prefix"]):]
        chat["history_think"] = ("always" if empty_block in (chat["think_open"] + chat["think_close"], chat.get("think_empty")) else
                                 "close" if empty_block and empty_block == chat["think_close"] else "nonempty")
        if empty_block not in ("", chat["think_open"] + chat["think_close"], chat["think_close"]):
            notes.append(f"empty reasoning renders as {empty_block!r} (not modeled)")
    else:
        chat["think_open"], chat["think_close"], chat["history_think"] = "", "", "nonempty"
    early = T.render([{"role": "user", "content": "USERPROBE1"},
                      {"role": "assistant", "content": "ASSTPROBE1", "reasoning_content": "REASONPROBE"},
                      {"role": "user", "content": "USERPROBE2"}], **hist_kw)
    # Qwen-style templates drop reasoning from turns before the last user query.
    chat["history_think_scope"] = "all" if "REASONPROBE" in early else "after_last_query"
    if hist_kw and chat["think_open"]:
        # Thinking off: every assistant turn renders think_close alone, its reasoning dropped (history_think_off "close").
        off = between(agent(calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"), enable_thinking=False), "USERPROBE1", "ASSTPROBE1")
        if off != chat["suffix"] + chat["assistant_prefix"] + chat["think_close"]:
            raise ProbeError(f"assistant turn with thinking off renders {off!r} (not modeled)")
        chat["history_think_off"] = "close"
        notes.append(f"reasoning shows in history only with thinking on; with it off every assistant turn renders "
                     f"{chat['think_close']!r} alone (history_think_off)")
    elif chat["think_open"] and g_on != g_off and "REASONPROBE" in mid_r:
        # The same with thinking on by default (Laguna-S-2.1): the default render above shows the reasoning.
        off = between(agent(calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"), enable_thinking=False), "USERPROBE1", "ASSTPROBE1")
        if off == chat["suffix"] + chat["assistant_prefix"] + chat["think_close"]:
            chat["history_think_off"] = "close"
            notes.append(f"with thinking off every assistant turn renders {chat['think_close']!r} alone, "
                         f"its reasoning dropped (history_think_off)")
    # ... but some keep an empty think block there (MiniCPM-V 4.6/4.7: <think>\n\n</think>\n\n). Present only then.
    if chat["history_think_scope"] == "after_last_query" and chat["think_open"]:
        empty = chat["assistant_prefix"] + chat.get("think_empty", chat["think_open"] + chat["think_close"])
        tail = chat["think_close"][len(chat["think_close"].rstrip()):]
        mid_e = between(early, "USERPROBE1", "ASSTPROBE1")
        if mid_e.endswith(empty):
            chat["history_think_before"] = "empty"
            notes.append("turns before the last user query keep an empty think block")
        elif "think_empty" in chat and tail and mid_e.endswith(empty + tail):
            chat["history_think_before"] = "empty"
            chat["think_empty_tail"] = tail
            notes.append(f"turns before the last user query keep an empty think block, then {tail!r} when they had reasoning")
    think_marker = chat["think_open"].strip() or "<think>"
    thinks = any(think_marker in g for g in (g_default, g_on)) or bool(chat["think_open"])
    plain = g_off if g_off != g_on else g_default
    think = g_on if g_on != g_off else g_default
    if thinks and chat["think_open"] and not think.endswith(chat["think_open"]):
        # The model emits <think> itself (Qwen3 hybrid); open the block in the prompt so
        # output starts in the reasoning channel. Deliberate deviation: +2 prompt tokens.
        think = think + chat["think_open"]
        notes.append("generation_prompt appends think_open (the model would emit it): +tokens vs the template")
    toggle = g_on != g_off
    chat["generation_prompt"] = think if thinks else g_default
    # Thinking never: the default prompt, also when enable_thinking=false prints an empty think block (SmolLM3)
    chat["generation_prompt_plain"] = plain if toggle and thinks else chat["generation_prompt"]
    chat["thinking"] = "toggle" if (thinks and toggle) else ("always" if thinks else "never")
    chat["thinking_default"] = bool(thinks and (not toggle or g_default == g_on))
    chat["starts_in_reasoning"] = bool(thinks)
    chat["think_end"] = chat["think_close"].strip() or "</think>"
    if chat["thinking"] != "toggle" and chat.pop("user_think_off_marker", None):   # only a thinking toggle sets it
        notes[:] = [n for n in notes if "(user_think_off_marker)" not in n]
    base, said = dict(chat), len(notes)
    try:
        return tools_block(T, chat, notes, bos, kw0)
    except (ProbeError, ValueError, KeyError, IndexError) as e:
        del notes[said:]
        return without_tools(base, notes, f"{type(e).__name__}: {e}"), notes


def without_tools(chat, notes, reason):
    """A chat-only copy of CHAT for a template whose tool format is not modeled (REASON): requests' tools are ignored and
    no call is parsed (call_format none, the card says tool calling "no"); verify() renders the template without tools.
    The chat part must still verify on its own."""
    chat = {k: v for k, v in chat.items() if not k.startswith("tools_") and k not in ("call_arguments_key", "calls_drop_content",
                                                                                         "tool_content_json", "default_system_tools")}
    chat.update(CHAT_ONLY)
    chat["tools_unsupported"] = reason[:300]
    chat["terminal"] = asst_suffix(chat).strip() or asst_suffix(chat)
    notes.append(f"tool format not modeled ({reason[:160]}): chat-only block, tool calling disabled (call_format none)")
    return chat


def tools_only_failures(results):
    """Whether verify()'s RESULTS fail only in conversations with tools (the chat part reproduces the template)."""
    failed = [name.split(" (")[0] for name, ok, _ in results if ok is False]
    return bool(failed) and not set(failed) & {"chat", "system + multi-turn"}


def tools_block(T, chat, notes, bos, kw0):
    """The tools, tool-call and tool-result fields of CHAT (derive's chat part done) -> (chat, notes)."""
    t_plain = T.render([{"role": "user", "content": "USERPROBE1"}], tools=TOOLS, **kw0)
    if t_plain == T.render([{"role": "user", "content": "USERPROBE1"}], **kw0) and T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"}], tools=TOOLS, **kw0) \
            == T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"}], **kw0):
        # The template ignores tools (a plain chat model, e.g. bare ChatML): a chat-only block. Requests' tools are
        # ignored as the template does, no call is parsed, and the card says tool calling "no" (agent gate n/a).
        chat.update(CHAT_ONLY)
        chat["terminal"] = asst_suffix(chat).strip() or asst_suffix(chat)
        notes.append("template ignores tools: chat-only block, tool calling unsupported (call_format none)")
        return chat, notes
    t_sys = T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"}], tools=TOOLS, **kw0)
    printed = None
    for indent in (None, 4, 2):   # tojson(indent=N) (Llama 3: 4): tools_indent, present only then
        for only in (False, True):
            for seps in ((", ", ": "), (",", ":")) if indent is None else ((",", ": "),):
                cand = [json.dumps(t["function"] if only else t, ensure_ascii=False, separators=seps, indent=indent) for t in TOOLS]
                if all(c in t_plain for c in cand):
                    printed, chat["tools_function_only"] = cand, only
                    if indent:
                        chat["tools_indent"] = indent
                        notes.append(f"template prints tools with indent {indent} (Loom re-indents the request's tool JSON)")
                    elif seps != (", ", ": "):   # control.loom compacts each tool's JSON (host json codec)
                        chat["tools_compact"] = True
                        notes.append("template prints tools compactly (tools_compact)")
                    break
            if printed:
                break
        if printed:
            break
    if not printed and all(xml_tool(t) in t_plain for t in TOOLS):
        # Tool declarations as XML elements (Qwen3-Coder: <function><name>..</name><parameters>..): tools_format "xml".
        printed, chat["tools_function_only"], chat["tools_format"] = [xml_tool(t) for t in TOOLS], True, "xml"
        notes.append("template declares tools as XML elements (tools_format xml)")
    if not printed:
        raise ProbeError("tool definitions are not printed as JSON objects or XML elements one per line; fill tools_* by hand")
    first_tool = t_plain.index(printed[0])
    in_user = t_plain.rfind(chat["user_prefix"], 0, first_tool)
    if in_user >= 0 and chat["suffix"] not in t_plain[in_user + len(chat["user_prefix"]):first_tool]:
        # Tools open the first user message (Llama 3); the always-printed system block takes another preamble
        # (system_preamble_tools: "Environment: ipython\n" + the preamble). tools_in_user, present only then.
        if "system_preamble" not in chat:
            raise ProbeError("tools in the first user message without an always-printed system block (not modeled)")
        chat["tools_in_user"] = True
        sys_block = t_plain[len(bos) if bos and t_plain.startswith(bos) else 0:in_user]
        body = sys_block[len(chat["system_prefix"]):len(sys_block) - len(chat["suffix"])]
        if not (sys_block.startswith(chat["system_prefix"]) and sys_block.endswith(chat["suffix"]) and body.endswith(chat["default_system"])):
            raise ProbeError(f"system block with tools has an unexpected shape: {sys_block[:200]!r}")
        chat["system_preamble_tools"] = body[:len(body) - len(chat["default_system"])]
        user_text = t_plain[in_user + len(chat["user_prefix"]):t_plain.index("USERPROBE1")]
        i0, i1 = user_text.index(printed[0]), user_text.index(printed[1])
        chat["tools_prefix"], chat["tools_suffix"] = user_text[:i0], user_text[i1 + len(printed[1]):]
        chat["tool_line_prefix"], chat["tool_separator"] = "", user_text[i0 + len(printed[0]):i1]
        chat["tools_after_system"], chat["tools_system_separator"] = True, ""
        notes.append("tools are printed in the first user message")
    else:
        block = t_plain[:t_plain.index("USERPROBE1")]
        if block.startswith(bos) and bos:
            block = block[len(bos):]
        block = block[:len(block) - len(chat["user_prefix"])]
        if not (block.startswith(chat["system_prefix"]) and block.endswith(sys_suffix(chat))):
            raise ProbeError(f"tools are not rendered as a system block: {block[:200]!r}")
        body = block[len(chat["system_prefix"]):len(block) - len(sys_suffix(chat))]
        lead = chat.get("system_lead", "")
        tail = chat["system_lead_separator"] + lead if chat.get("system_lead_after") else ""
        if tail:
            if not body.endswith(tail):
                raise ProbeError(f"tools block is not followed by the default system prompt: {body[-200:]!r}")
            body, lead = body[:len(body) - len(tail)], ""
        if lead:
            if not body.startswith(lead):
                raise ProbeError(f"tools block does not follow the default system prompt: {body[:200]!r}")
            body = body[len(lead):]
        i0, i1 = body.index(printed[0]), body.index(printed[1])
        # Each tool is preceded by tool_line_prefix (Qwen: "\n"; GLM: "").
        line = body[i0 + len(printed[0]):i1]
        if line and body[:i0].endswith(line) and not line.strip():
            # Every tool is preceded by tool_line_prefix (Qwen: "\n"; GLM: "").
            chat["tool_line_prefix"], chat["tool_separator"] = line, ""
        else:
            # Tools joined by a separator printed between them only (LFM2: ", " inside "[...]").
            chat["tool_line_prefix"], chat["tool_separator"] = "", line
            line = ""
        tools_prefix, tools_suffix = body[:i0 - len(line)] if line else body[:i0], body[i1 + len(printed[1]):]
        s_body = t_sys[:t_sys.index("USERPROBE1")]
        s_body = s_body[len(bos) if bos and s_body.startswith(bos) else 0:]
        s_body = s_body[len(chat["system_prefix"]):len(s_body) - len(chat["user_prefix"]) - len(sys_suffix(chat))]
        if tail:
            if not s_body.endswith(tail):
                raise ProbeError(f"tools and system message are not followed by the default system prompt: {s_body[-200:]!r}")
            s_body = s_body[:len(s_body) - len(tail)]
        if lead:
            s_body = s_body[len(lead):] if s_body.startswith(lead) else s_body
            if s_body.startswith("SYSPROBE"):
                raise ProbeError("system message before the tools block after the default system prompt (not modeled)")
        if s_body.startswith("SYSPROBE"):
            chat["tools_after_system"] = True
            rest = s_body[len("SYSPROBE"):]
            lead = rest[:rest.index(printed[0]) - len(line)]
            body_start = len(lead) - len(lead.lstrip())
            # Tools in their own system block after the system message (Flint: "<|system|>SYS<|system|>\n# Tools"):
            # the second role tag belongs to the separator, not to the tools prefix.
            if chat["system_prefix"] and lead.startswith(chat["system_prefix"]):
                body_start = len(chat["system_prefix"])
            chat["tools_system_separator"], chat["tools_prefix"] = lead[:body_start], lead[body_start:]
        elif s_body.endswith("SYSPROBE"):
            chat["tools_after_system"] = False
            rest = s_body[:-len("SYSPROBE")]
            chat["tools_prefix"] = rest[:rest.index(printed[0]) - len(line)]
            after = rest[rest.index(printed[1]) + len(printed[1]):]
            if not after.startswith(tools_suffix):
                raise ProbeError("tools suffix differs when a system message follows")
            chat["tools_system_separator"] = after[len(tools_suffix):]
        else:
            raise ProbeError(f"system message is not merged with the tools block: {s_body[:200]!r}")
        chat["tools_suffix"] = tools_suffix
        # Without a system message the tools block follows the default system prompt and its separator, unless the
        # template swaps in another one when tools are present (Nanbeige: a "tool-calling expert" prompt, with no
        # separator): default_system_tools is that text, separator included. Present only when it differs.
        if chat["tools_after_system"]:
            plain_lead = tools_prefix
            default = chat["default_system"]
            if plain_lead != (default + chat["tools_system_separator"] if default else "") + chat["tools_prefix"]:
                if not plain_lead.endswith(chat["tools_prefix"]):
                    raise ProbeError(f"tools block without a system message has an unexpected lead: {plain_lead[:200]!r}")
                chat["default_system_tools"] = plain_lead[:len(plain_lead) - len(chat["tools_prefix"])]
                notes.append(f"template swaps the default system prompt when tools are present: "
                             f"{chat['default_system_tools'][:60]!r}...")
    # Tool calls.
    calls_probe = lambda calls: T.render([{"role": "user", "content": "USERPROBE1"}, calls_msg("ASSTPROBE1", calls),
                                          {"role": "tool", "tool_call_id": "call_0", "content": "TOOLPROBE1"},
                                          {"role": "tool", "tool_call_id": "call_1", "content": "TOOLPROBE2"},
                                          {"role": "user", "content": "USERPROBE2"}], tools=TOOLS)
    try:
        two, single_call = calls_probe([CALL1, CALL2]), False
    except ProbeError:   # one call per turn (Llama 3 raises on parallel calls; verify's parallel probe then SKIPs)
        two, single_call = calls_probe([CALL1]), True
        notes.append("template accepts one tool call per assistant turn")
    if "ASSTPROBE1" not in two:
        # The template drops the content of an assistant turn that has calls (Llama 3): calls_drop_content, present
        # only then. The probe's content marker is put back where the content would be, for the framing below.
        chat["calls_drop_content"] = True
        at = two.index(chat["assistant_prefix"], two.index("USERPROBE1")) + len(chat["assistant_prefix"])
        two = two[:at] + "ASSTPROBE1" + two[at:]
        notes.append("an assistant turn with tool calls renders no content")
    turn = two[two.index("ASSTPROBE1"):]
    if "get_weather(city=" in turn:
        # Pythonic calls (LFM2): <|tool_call_start|>[f(a='x', b=3), g()]<|tool_call_end|>
        chat["call_format"] = "pythonic"
        name0 = turn.index("get_weather(")
        chat["calls_open"] = opened = turn[len("ASSTPROBE1"):name0]
        end1 = turn.index(")", name0) + 1
        chat["call_separator"] = turn[end1:turn.index("search(", end1)]
        close_at = turn.index(")", turn.index("search(")) + 1
        chat["calls_close"] = turn[close_at:turn.index(asst_suffix(chat), close_at)]
        chat["call_marker"] = opened.rstrip("[(")  # output_next stops content here
        chat["call_end"] = chat["calls_close"].lstrip("])")
        chat["content_call_separator"] = ""
        if not opened.startswith(chat["call_marker"]) or not chat["call_marker"]:
            raise ProbeError(f"unexpected pythonic call framing: {opened!r}")
        after_calls = turn[close_at + len(chat["calls_close"]):]
        two = "ASSTPROBE1" + after_calls  # tool-response framing below
        end2 = len("ASSTPROBE1")
    elif '{"name": "get_weather", "' in turn and "<tool_call>" not in turn:
        # Bare JSON calls (Llama 3: {"name": NAME, "parameters": ARGS}): call_arguments_key names the arguments.
        chat["call_format"] = "json"
        key_at = turn.index('{"name": "get_weather", "') + len('{"name": "get_weather", "')
        chat["call_arguments_key"] = turn[key_at:turn.index('"', key_at)]
    elif '{"name": "get_weather"' in turn:
        chat["call_format"] = "hermes"
    elif "<function=get_weather>" in turn:
        chat["call_format"] = "qwen_xml"
    elif "get_weather<arg_key>" in turn:
        chat["call_format"] = "glm"
    else:
        raise ProbeError("unknown tool-call format: " + turn[:300])
    if chat["call_format"] == "json":
        chat["calls_open"] = chat["calls_close"] = chat["call_end"] = ""
        chat["call_marker"] = '{"name"'   # output_next ends content here
        start1 = two.index('{"name": "get_weather"', two.index("ASSTPROBE1"))
        chat["content_call_separator"] = two[two.index("ASSTPROBE1") + len("ASSTPROBE1"):start1]
        end1 = start1 + len(render_call(chat, CALL1))
        if two[start1:end1] != render_call(chat, CALL1):
            raise ProbeError(f"JSON call printed differently: {two[start1:end1 + 20]!r}")
        if single_call:
            chat["call_separator"], end2 = "", end1
        else:
            start2 = two.index('{"name": "search"', end1)
            chat["call_separator"], end2 = two[end1:start2], start2 + len(render_call(chat, CALL2))
    elif chat["call_format"] != "pythonic":
        chat["calls_open"] = chat["calls_close"] = chat["call_end"] = ""
        start1 = two.index("<tool_call>", two.index("ASSTPROBE1"))
        chat["call_marker"] = "<tool_call>"
        chat["content_call_separator"] = two[two.index("ASSTPROBE1") + len("ASSTPROBE1"):start1]
        end1 = two.index("</tool_call>", start1) + len("</tool_call>")
        start2 = two.index("<tool_call>", end1)
        chat["call_separator"] = two[end1:start2]
        end2 = two.index("</tool_call>", start2) + len("</tool_call>")
    after_calls = two[end2:]
    if not after_calls.startswith(asst_suffix(chat)):
        raise ProbeError(f"assistant turn with calls is not closed by the suffix: {after_calls[:80]!r}")
    after_calls = after_calls[len(asst_suffix(chat)):]
    if '"TOOLPROBE1"' in after_calls and '"TOOLPROBE2"' in after_calls:
        # Tool results printed as JSON strings (Llama 3: content | tojson): tool_content_json, present only then.
        chat["tool_content_json"] = True
        after_calls = after_calls.replace('"TOOLPROBE1"', "TOOLPROBE1").replace('"TOOLPROBE2"', "TOOLPROBE2")
        notes.append("tool results are printed as JSON strings")
    pre = after_calls[:after_calls.index("TOOLPROBE1")]
    mid = between(after_calls, "TOOLPROBE1", "TOOLPROBE2")
    post = after_calls[after_calls.index("TOOLPROBE2") + len("TOOLPROBE2"):after_calls.index("USERPROBE2")]
    post = post[:len(post) - len(chat["user_prefix"])]
    splits = [k for k in range(len(mid) + 1) if pre.endswith(mid[k:]) and post.startswith(mid[:k])]
    if not splits:
        raise ProbeError(f"cannot split tool-response framing: pre={pre!r} mid={mid!r} post={post!r}")
    # The first split that cuts no <...> tag in two (Spark-X2.5: '<|Tool|>' and '</tool_response>' both end in '>'),
    # else the first one.
    open_tag = lambda t: t.rfind("<") > t.rfind(">")
    k = next((k for k in splits if not open_tag(pre[:len(pre) - len(mid) + k]) and not open_tag(mid[:k])), splits[0])
    item_suffix, item_prefix = mid[:k], mid[k:]
    chat["tool_turn_prefix"] = pre[:len(pre) - len(item_prefix)]
    chat["tool_item_prefix"], chat["tool_item_suffix"] = item_prefix, item_suffix
    chat["tool_turn_suffix"] = post[len(item_suffix):]
    chat["terminal"] = asst_suffix(chat).strip() or asst_suffix(chat)
    return chat, notes


def simulate(chat, messages, tools=None, gen=False, enable_thinking=None, reasoning_effort=None):
    """Python model of control.loom's rendering (chat_begin + chat_message + chat_end)."""
    if chat.get("format") == "gemma4":
        return simulate_gemma4(chat, messages, tools, gen, enable_thinking)
    if chat.get("call_format") == "harmony":
        return harmony_simulate(chat, messages, tools, gen, enable_thinking, reasoning_effort)
    if chat.get("call_format") == "atem":
        return atem_simulate(chat, messages, tools, gen, enable_thinking)
    tools = None if chat.get("call_format") == "none" else tools   # a chat-only block ignores tools, as its template does
    if "system_in_last_user" in chat and messages and messages[0]["role"] == "system":
        # The system message's text opens the last user message (templates/control_last_user.loom).
        text = lambda m: m["content"] if isinstance(m.get("content"), str) else "".join(
            p.get("text", "") for p in m.get("content") or [] if p.get("type") == "text")
        system, messages = text(messages[0]), list(messages[1:])
        last = max([i for i, m in enumerate(messages) if m["role"] == "user"], default=None)
        if last is not None:
            messages[last] = {**messages[last], "content": system + chat["system_in_last_user"] + text(messages[last])}
    trim = (lambda s: s.strip()) if chat["trim_content"] else (lambda s: s)
    out = chat.get("bos", "")
    first_system = messages and messages[0]["role"] == "system" and isinstance(messages[0]["content"], str)
    sys_text = trim(messages[0]["content"]) if first_system else ""
    folded = first_system and bool(chat.get("system_in_user"))   # printed at the start of the first user turn
    if folded:
        sys_text = (trim if chat.get("system_in_user_trim") else (lambda s: s))(messages[0]["content"])
    use_default = not first_system and chat["default_system"]
    body = chat["default_system"] if use_default else sys_text
    # Thinking: the default, then enable_thinking, then reasoning_effort ("none" turns it off).
    toggle = chat["thinking"] == "toggle"
    on = chat["thinking_default"] if enable_thinking is None or not toggle else enable_thinking
    on = reasoning_effort != "none" if toggle and reasoning_effort is not None else on
    # Reasoning instructions (Qwen3.8) open the system block with thinking on; the block then also takes
    # the first system message when there are no tools.
    table = chat.get("reasoning_instructions") or {}
    instr = table.get(reasoning_effort, table.get(chat.get("reasoning_effort_default"), "")) if on else ""
    instructed = lambda b: instr + chat["reasoning_separator"] + b if instr and b else instr or b
    if chat.get("reasoning_after_system"):   # Inkling: the instructions follow the system message
        instructed = lambda b: b + chat["reasoning_separator"] + instr if instr and b else instr or b
    preamble = "system_preamble" in chat   # Llama 3: the system block is always printed, opening with fixed text
    in_user = bool(tools) and chat.get("tools_in_user", False)   # Llama 3: tools open the first user message
    system_lead = chat.get("system_lead", "")   # the default prompt that always opens the first system block
    if tools:
        seps = (",", ":") if chat.get("tools_compact") else None
        declare = xml_tool if chat.get("tools_format") == "xml" else lambda t: json.dumps(
            t["function"] if chat["tools_function_only"] else t, ensure_ascii=False, separators=seps, indent=chat.get("tools_indent"))
        printed = chat.get("tool_separator", "").join(chat["tool_line_prefix"] + declare(t) for t in tools)
        tb = chat["tools_prefix"] + printed + chat["tools_suffix"]
        sep = chat["tools_system_separator"] if body else ""
    if preamble:
        lead = chat["system_preamble_tools"] if tools else chat["system_preamble"]
        out += chat["system_prefix"] + lead + body + chat["suffix"]
    elif system_lead and chat.get("system_lead_after"):   # the tools block, the first system message, then the default prompt
        rest = tb + (chat["tools_system_separator"] + body if body else "") if tools else body
        out += chat["system_prefix"] + rest + (chat["system_lead_separator"] if rest else "") + system_lead + sys_suffix(chat)
    elif system_lead:   # the default prompt (+ effort instructions), the tools block, then the first system message
        rest = (tb if tools else "") + ((chat["tools_system_separator"] if tools else chat["system_lead_separator"]) + body if body else "")
        out += chat["system_prefix"] + system_lead + instr + rest + sys_suffix(chat)
    elif tools:
        sep = chat["tools_system_separator"] if body else ""
        if not first_system and "default_system_tools" in chat:   # the template's tools-time default, separator included
            body, sep = chat["default_system_tools"], ""
        merged = body + sep + tb if chat["tools_after_system"] else tb + sep + body
        out += chat["system_prefix"] + instructed(merged) + sys_suffix(chat)
    elif instr:
        out += chat["system_prefix"] + instructed(body) + sys_suffix(chat)
    elif use_default:
        out += chat["system_prefix"] + chat["default_system"] + sys_suffix(chat)
    prior = None
    last_query = max([i for i, m in enumerate(messages) if m["role"] == "user"], default=-1)
    for i, m in enumerate(messages):
        role, text = m["role"], trim(m.get("content") or "")
        if prior == "tool" and role != "tool":
            out += chat["tool_turn_suffix"]
        if role == "system" and i == 0 and (tools or instr or preamble or system_lead or folded) and first_system:
            pass
        elif folded and i == 1:
            out += chat["user_prefix"] + sys_text + chat["system_in_user"] + text + chat["suffix"]
        elif in_user:   # the first message after the system block takes the tools, whatever its role (as the template)
            out += chat["user_prefix"] + tb + text + chat["suffix"]
            in_user = False
        elif role == "tool":
            if chat.get("tool_content_json"):
                text = json.dumps(m.get("content") or "", ensure_ascii=False)
            out += ("" if prior == "tool" else chat["tool_turn_prefix"]) + chat["tool_item_prefix"] + text + chat["tool_item_suffix"]
        elif role == "assistant":
            thought = (m.get("reasoning_content") or "").strip()
            shown = chat["history_think_scope"] == "all" or i > last_query
            think = chat["think_open"] + thought + chat["think_close"] if shown and (thought or chat["history_think"] == "always") and chat["think_open"] else ""
            think = chat["think_close"] if shown and not thought and chat["history_think"] == "close" else think
            think = chat["think_empty"] if think and not thought and "think_empty" in chat else think
            think = chat["think_close"] if not on and chat.get("history_think_off") == "close" else think
            if not shown and chat.get("history_think_before") == "empty":
                think = chat.get("think_empty", chat["think_open"] + chat["think_close"])
                think += chat.get("think_empty_tail", "") if thought else ""
            calls = render_calls(chat, m.get("tool_calls") or [])
            text = "" if calls and chat.get("calls_drop_content") else text
            sep = chat["content_call_separator"] if text and calls else ""
            out += chat["assistant_prefix"] + think + text + sep + calls + asst_suffix(chat)
        elif role == "user":
            marker = chat.get("user_think_off_marker", "") if not on else ""
            raw = m.get("content") or ""
            raw = raw if isinstance(raw, str) else "".join(p.get("text", "") for p in raw)
            out += chat["user_prefix"] + text + ("" if raw.endswith(marker) else marker) + chat["suffix"]
        else:
            out += chat["system_prefix"] + text + sys_suffix(chat)
        prior = role
    if gen:
        if prior == "tool":
            out += chat["tool_turn_suffix"]
        out += chat["generation_prompt"] if on else chat["generation_prompt_plain"]
    elif prior == "tool":
        out += chat["tool_turn_suffix"]
    return out


def render_calls(chat, tool_calls):
    """All of an assistant turn's calls as control.loom prints them (render_tool per call + CALLS_CLOSE)."""
    if chat.get("call_format") == "harmony":
        return harmony_render_calls(tool_calls)
    if chat.get("call_format") == "atem":
        return atem_render_calls(tool_calls)
    calls = "".join((chat["call_separator"] if j else "") + render_call(chat, c["function"]) for j, c in enumerate(tool_calls))
    if calls and chat.get("calls_open"):
        calls = chat["calls_open"] + calls + chat["calls_close"]
    return calls


def render_call(chat, call):
    if chat["call_format"] == "gemma4":
        return g4_call(call)
    args = call["arguments"]
    if chat["call_format"] == "hermes":
        a = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        return '<tool_call>\n{"name": "' + call["name"] + '", "arguments": ' + a + "}\n</tool_call>"
    if chat["call_format"] == "json":   # the arguments as an object (llama.cpp parses a string before rendering)
        a = json.dumps(json.loads(args) if isinstance(args, str) else args, ensure_ascii=False)
        return '{"name": "' + call["name"] + '", "' + chat["call_arguments_key"] + '": ' + a + "}"
    args = json.loads(args) if isinstance(args, str) else args
    if chat["call_format"] == "pythonic":
        return call["name"] + "(" + ", ".join(f"{k}={py_value(v)}" for k, v in args.items()) + ")"
    val = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    if chat["call_format"] == "qwen_xml":
        return ("<tool_call>\n<function=" + call["name"] + ">\n"
                + "".join(f"<parameter={k}>\n{val(v)}\n</parameter>\n" for k, v in args.items())
                + "</function>\n</tool_call>")
    return ("<tool_call>" + call["name"]
            + "".join(f"<arg_key>{k}</arg_key><arg_value>{val(v)}</arg_value>" for k, v in args.items()) + "</tool_call>")


def xml_tool(tool):
    """One tool declaration as Qwen3-Coder's template prints it (control.loom @xml_tool, chat.tools_format "xml"):
    the function's name, trimmed description, each parameter's name, type, trimmed description and other keys,
    then the parameters' and the function's other keys, each as <key>value</key>. A value is printed as Jinja's
    `| string` (Loom prints the request's JSON text for containers and numbers: py_value), so a list-valued
    parameter type prints as JSON where the template prints Python's repr."""
    string = lambda v: v if isinstance(v, str) else py_value(v)
    t = tool.get("function", tool)
    extra = lambda d, handled: "".join(f"\n<{k}>{string(v)}</{k}>" for k, v in d.items() if k not in handled) \
        if isinstance(d, dict) else ""
    out = "<function>\n<name>" + string(t["name"]) + "</name>"
    if "description" in t:
        out += "\n<description>" + string(t["description"]).strip() + "</description>"
    out += "\n<parameters>"
    params = t.get("parameters")
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        for name, fields in params["properties"].items():
            out += "\n<parameter>\n<name>" + name + "</name>"
            if isinstance(fields, dict) and "type" in fields:
                out += "\n<type>" + string(fields["type"]) + "</type>"
            if isinstance(fields, dict) and "description" in fields:
                out += "\n<description>" + string(fields["description"]).strip() + "</description>"
            out += extra(fields, ("name", "type", "description")) + "\n</parameter>"
    out += extra(params, ("type", "properties")) + "\n</parameters>"
    return out + extra(t, ("type", "name", "description", "parameters")) + "\n</function>"


# Declarations with every key kind xml_tool models: no description, nested and list values, numbers, booleans, null,
# a parameter without a type, parameters without properties, and keys beside the function's own.
TYPED_TOOLS = [
    {"type": "function", "function": {"name": "edit_file", "description": "  Edit a file.\n", "strict": True,
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string", "description": " Absolute path. "},
         "mode": {"type": "string", "enum": ["append", "replace"], "default": "replace"},
         "lines": {"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": 100},
         "ratio": {"type": "number", "minimum": 0.5, "exclusiveMaximum": False, "nullable": None},
         "anything": {"description": "No type."}},
         "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}},
]


def py_value(v):
    """LFM2 template's format_arg_value: quoted escaped strings, tojson containers, str() otherwise."""
    if isinstance(v, str):
        return "'" + v.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "\\r") + "'"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


TYPED_CALL = {"name": "get_weather", "arguments": {"city": "O'Hare \\ \"x\"\nline", "days": 3, "ratio": 0.5, "flag": True,
                                                   "off": False, "none": None, "tags": ["a", 1], "opts": {"k": "v", "n": [1, 2]}}}

CONVERSATIONS = [
    ("chat", [{"role": "user", "content": "Hi there"}], None),
    ("system + multi-turn", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "One"},
                             {"role": "assistant", "content": "Two"}, {"role": "user", "content": "Three"}], None),
    ("tools", [{"role": "user", "content": "Weather in Paris?"}], TOOLS),
    ("system + tools", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather?"}], TOOLS),
    ("agent loop", [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Weather in Paris?"},
                    calls_msg("", [{"name": "get_weather", "arguments": {"city": "Paris"}}], reasoning="Need the tool."),
                    {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp\": 18}"}], TOOLS),
    ("parallel calls", [{"role": "user", "content": "Weather and search"},
                        calls_msg("Checking.", [CALL1, CALL2], reasoning="Two tools."),
                        {"role": "tool", "tool_call_id": "call_0", "content": "sunny"},
                        {"role": "tool", "tool_call_id": "call_1", "content": "9-18"}], TOOLS),
]
# verify() adds it for templates with a think block: how an earlier turn's reasoning renders.
REASONING_HISTORY = ("reasoning in history", [{"role": "user", "content": "One"},
                                              {"role": "assistant", "content": "Two", "reasoning_content": "Count."},
                                              {"role": "user", "content": "Three"}], None)


# Gemma 4 look-ahead cases: a multi-step tool loop inside one model turn, a tool result followed by a
# user turn, calls with no result yet, content parts, nested/typed tool schemas and arguments.
RICH_TOOLS = [
    {"type": "function", "function": {"name": "book", "description": "Book a table.", "parameters": {
        "type": "object", "required": ["where", "when"], "properties": {
            "where": {"type": "string", "description": "Restaurant", "enum": ["Chez A", "B's"]},
            "when": {"type": "object", "description": "Time slot", "properties": {
                "day": {"type": "string"}, "hour": {"type": "integer", "nullable": True}}, "required": ["day"]},
            "Party": {"type": "number"}, "vegan": {"type": "boolean"},
            "notes": {"type": "array", "items": {"type": "string"}},
            "guests": {"type": "array", "description": "People", "items": {"type": "object", "properties": {
                "name": {"type": "string"}}, "required": ["name"]}}}}}},
    {"type": "function", "function": {"name": "now", "description": "Current time.", "parameters": {"type": "object", "properties": {}}}},
]
GEMMA4_CONVERSATIONS = [
    ("tool loop, two steps", [{"role": "user", "content": "Weather in Paris then search"},
                              calls_msg("", [CALL1], reasoning="First weather."),
                              {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp\": 18}"},
                              calls_msg("Now searching.", [CALL2], reasoning="Then search."),
                              {"role": "tool", "tool_call_id": "call_0", "content": "9-18"}], TOOLS),
    ("tool loop, answered, next query", [{"role": "system", "content": " Sys. "}, {"role": "user", "content": "Weather?"},
                                         calls_msg("", [CALL1], reasoning="r1"),
                                         {"role": "tool", "tool_call_id": "call_0", "content": " sunny\n"},
                                         {"role": "assistant", "content": "It is sunny.", "reasoning_content": "r2"},
                                         {"role": "user", "content": "Thanks"}], TOOLS),
    ("tool result then user", [{"role": "user", "content": "A"}, calls_msg("x", [CALL2]),
                               {"role": "tool", "tool_call_id": "zzz", "name": "search", "content": "r"},
                               {"role": "user", "content": "B"}], TOOLS),
    ("call without result", [{"role": "user", "content": "A"}, calls_msg("", [CALL1])], TOOLS),
    ("content and call without result", [{"role": "user", "content": "A"}, calls_msg("Checking.", [CALL1], reasoning="R")], TOOLS),
    ("unnamed tool result", [{"role": "user", "content": "A"}, calls_msg("", [CALL1]),
                             {"role": "tool", "tool_call_id": "nope", "content": "r"}], TOOLS),
    ("content parts", [{"role": "user", "content": [{"type": "text", "text": " Hi "}, {"type": "text", "text": "there "}]},
                       {"role": "assistant", "content": "Yo"}, {"role": "user", "content": "Q"}], None),
    ("rich schema + nested args", [{"role": "user", "content": "Book"},
                                   calls_msg("", [{"name": "book", "arguments": {"where": "B's", "when": {"hour": 19, "day": "Fri"},
                                                   "Party": 2.5, "vegan": True, "notes": ["a \"q\"", None],
                                                   "guests": [{"name": "Al"}]}}, {"name": "now", "arguments": {}}]),
                                   {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
                                   {"role": "tool", "tool_call_id": "call_1", "content": "12:00"}], RICH_TOOLS),
]


# ---- Gemma 4 (`<|turn>role\n...<turn|>\n`, model role, `<|channel>thought` reasoning, `<|tool_call>call:NAME{...}`) ----
# The template has look-ahead (an assistant turn's close depends on what follows; tool responses are
# rendered inside the model turn, named by the matching call id) and a custom, non-JSON tool
# declaration syntax. simulate_gemma4() renders the way control.loom does: one message at a time, the
# previous assistant turn's close deferred to the next non-tool message or the generation prompt.
G4_Q = '<|"|>'


def g4_items(d):
    """Jinja dictsort (case-insensitive by key)."""
    return sorted(d.items(), key=lambda kv: kv[0].lower() if isinstance(kv[0], str) else kv[0])


def g4_arg(a, escape_keys=True):
    """format_argument macro."""
    if a is None:
        return "null"
    if isinstance(a, str):
        return G4_Q + a + G4_Q
    if isinstance(a, bool):
        return "true" if a else "false"
    if isinstance(a, dict):
        return "{" + ",".join(((G4_Q + k + G4_Q) if escape_keys else k) + ":" + g4_arg(v, escape_keys)
                              for k, v in g4_items(a)) + "}"
    if isinstance(a, (list, tuple)):
        return "[" + ",".join(g4_arg(v, escape_keys) for v in a) + "]"
    return str(a)


def g4_upper(v):
    return v.upper() if isinstance(v, str) else ""


def g4_params(properties, required, filter_keys=False):
    """format_parameters macro."""
    standard = ["description", "type", "properties", "required", "nullable"]
    out, first = "", True
    for key, value in g4_items(properties):
        if filter_keys and key in standard:
            continue
        if not first:
            out += ","
        first = False
        value = value if isinstance(value, dict) else {}
        out += key + ":{"
        comma = False

        def sep():
            nonlocal comma
            s = "," if comma else ""
            comma = True
            return s
        if value.get("description"):
            out += "description:" + G4_Q + str(value["description"]) + G4_Q
            comma = True
        t = g4_upper(value.get("type"))
        if t == "STRING":
            if value.get("enum"):
                out += sep() + "enum:" + g4_arg(value["enum"])
        elif t == "ARRAY":
            items = value.get("items")
            if isinstance(items, dict) and items:
                out += sep() + "items:{"
                f2 = True
                for ik, iv in g4_items(items):
                    if iv is None:
                        continue
                    if not f2:
                        out += ","
                    f2 = False
                    if ik == "properties":
                        out += "properties:{" + (g4_params(iv, items.get("required") or []) if isinstance(iv, dict) else "") + "}"
                    elif ik == "required":
                        out += "required:[" + ",".join(G4_Q + str(r) + G4_Q for r in iv) + "]"
                    elif ik == "type":
                        out += "type:" + (g4_arg(iv.upper()) if isinstance(iv, str) else g4_arg([str(x).upper() for x in iv]))
                    else:
                        out += ik + ":" + g4_arg(iv)
                out += "}"
        if value.get("nullable"):
            out += sep() + "nullable:true"
        if t == "OBJECT":
            if isinstance(value.get("properties"), dict):
                out += sep() + "properties:{" + g4_params(value["properties"], value.get("required") or []) + "}"
            else:
                out += sep() + "properties:{" + g4_params(value, value.get("required") or [], filter_keys=True) + "}"
            if value.get("required"):
                out += sep() + "required:[" + ",".join(G4_Q + str(r) + G4_Q for r in value["required"]) + "]"
        out += sep() + "type:" + G4_Q + t + G4_Q + "}"
    return out


def g4_declaration(tool):
    """format_function_declaration macro (| trim)."""
    f = tool["function"]
    s = "declaration:" + f["name"] + "{description:" + G4_Q + str(f.get("description") or "") + G4_Q
    p = f.get("parameters")
    if p:
        s += ",parameters:{"
        if p.get("properties"):
            s += "properties:{" + g4_params(p["properties"], p.get("required")) + "},"
        if p.get("required"):
            s += "required:[" + ",".join(G4_Q + str(r) + G4_Q for r in p["required"]) + "],"
        if p.get("type"):
            s += "type:" + G4_Q + g4_upper(p["type"]) + G4_Q + "}"
    if "response" in f:
        r = f["response"]
        s += ",response:{"
        if r.get("description"):
            s += "description:" + G4_Q + r["description"] + G4_Q + ","
        if g4_upper(r.get("type")) == "OBJECT":
            s += "type:" + G4_Q + "OBJECT" + G4_Q + "}"
    return (s + "}").strip()


def g4_call(call):
    args = call.get("arguments")
    args = json.loads(args) if isinstance(args, str) else (args or {})
    return ("<|tool_call>call:" + call["name"] + "{"
            + ",".join(k + ":" + g4_arg(v, escape_keys=False) for k, v in g4_items(args)) + "}<tool_call|>")


def g4_text(content, trim=False):
    """Message text; content parts are trimmed one by one (user/model) or joined as is (tool results)."""
    if isinstance(content, list):
        return "".join((p.get("text", "").strip() if trim else p.get("text", "")) for p in content if p.get("type") == "text")
    return (content or "").strip() if trim else (content or "")


def g4_close(c, pending, next_role):
    """How the template closes an assistant turn, given the next non-tool role (None: end)."""
    if pending["calls"] and not pending["responses"]:
        return c["tool_response_open"]
    if next_role == "assistant":
        return ""
    if pending["responses"] and not pending["content"] and next_role is None:
        return ""
    return c["suffix"]


def simulate_gemma4(c, messages, tools=None, gen=False, enable_thinking=None):
    on = c["thinking_default"] if enable_thinking is None or c["thinking"] != "toggle" else enable_thinking
    out = c.get("bos", "")
    first_system = bool(messages) and messages[0]["role"] == "system"
    if on or tools or first_system:
        out += c["system_prefix"] + (c["think_flag"] if on else "")
        if first_system:
            sys_content = messages[0]["content"]
            out += sys_content.strip() if isinstance(sys_content, str) else "".join(
                p.get("text", "").strip() + " " for p in sys_content)
        out += "".join(c["tool_decl_open"] + g4_declaration(t) + c["tool_decl_close"] for t in tools or [])
        out += c["suffix"]
    msgs = messages[1:] if first_system else messages
    last_user = max([i for i, m in enumerate(msgs) if m["role"] == "user"], default=-1)
    pending, prior, calls = None, None, []
    for i, m in enumerate(msgs):
        role = m["role"]
        if role == "tool":
            if pending and pending["calls"]:   # tool messages outside a call chain are not rendered
                name = next((x["function"]["name"] for x in calls if x.get("id") == m.get("tool_call_id")), None) \
                    or m.get("name") or "unknown"
                out += c["tool_item_prefix"] + name + c["tool_value_open"] + g4_arg(g4_text(m.get("content")), False) \
                    + c["tool_item_suffix"]
                pending["responses"] = True
            continue
        if pending:
            out += pending["later"] + g4_close(c, pending, role)
        pending = None
        if role == "assistant":
            if prior != "assistant":
                out += c["assistant_prefix"]
            thought = m.get("reasoning_content") or m.get("reasoning")
            if thought and i > last_user:
                out += c["think_open"] + thought + c["think_close"]
            text = g4_text(m.get("content"), trim=True)
            calls = m.get("tool_calls") or []
            # The content before the calls, or (content_after_calls) after the calls and their results.
            later = text if c.get("content_after_calls") else ""
            out += text[len(later):] + "".join(g4_call(x["function"]) for x in calls)
            pending = {"calls": bool(calls), "responses": False, "content": bool(text), "later": later}
        else:
            out += (c["user_prefix"] if role == "user" else c["system_prefix"]) + g4_text(m.get("content"), trim=True) + c["suffix"]
        prior = role
    after = None
    if pending:
        out += pending["later"] + g4_close(c, pending, None)
        if pending["calls"]:
            after = "response" if pending["responses"] else "call"
    if gen:
        if after is None:
            out += c["generation_prompt"] if on else c["generation_prompt_plain"]
        elif after == "response" and on:
            out += c["think_open"]
    return out


def derive_gemma4(T, bos):
    """Cuts the Gemma 4 strings out of the template and checks the fixed syntax control.loom implements."""
    c = {"format": "gemma4", "call_format": "gemma4"}
    c["bos"] = bos if bos and T.render([{"role": "user", "content": "USERPROBE1"}]).startswith(bos) else ""
    strip = lambda s: s[len(c["bos"]):] if c["bos"] and s.startswith(c["bos"]) else s
    r = strip(T.render([{"role": "system", "content": "SYSPROBE"}, {"role": "user", "content": "USERPROBE1"},
                        {"role": "assistant", "content": "ASSTPROBE1"}, {"role": "user", "content": "USERPROBE2"}]))
    c["system_prefix"] = r[:r.index("SYSPROBE")]
    single = strip(T.render([{"role": "user", "content": "USERPROBE1"}]))
    c["user_prefix"] = single[:single.index("USERPROBE1")]
    c["suffix"] = single[single.index("USERPROBE1") + len("USERPROBE1"):]
    gap = between(r, "USERPROBE1", "ASSTPROBE1")
    c["assistant_prefix"] = gap[len(c["suffix"]):]
    c["default_system"] = ""
    c["trim_content"] = True
    # Generation prompts with thinking on and off (Gemma 4 12B/26B: an empty thought channel only with thinking off).
    user1 = [{"role": "user", "content": "USERPROBE1"}]
    gen = lambda on: T.render(user1, gen=True, enable_thinking=on)[len(T.render(user1, enable_thinking=on)):]
    c["generation_prompt"], c["generation_prompt_plain"] = gen(True), gen(False)
    on = strip(T.render([{"role": "user", "content": "USERPROBE1"}], enable_thinking=True))
    if not on.endswith(single) or not on.startswith(c["system_prefix"]):
        raise ProbeError("enable_thinking does not add a system turn")
    c["think_flag"] = on[len(c["system_prefix"]):len(on) - len(single) - len(c["suffix"])]
    c["thinking"], c["thinking_default"] = "toggle", "<|think|>" in strip(T.render([{"role": "user", "content": "U"}], gen=True))
    agent = T.render([{"role": "user", "content": "USERPROBE1"}, calls_msg("ASSTPROBE1", [CALL1], reasoning="REASONPROBE"),
                      {"role": "tool", "tool_call_id": "call_0", "content": "TOOLPROBE1"}], tools=TOOLS)
    mid = between(agent, "USERPROBE1", "ASSTPROBE1")
    pre = mid[:mid.index("REASONPROBE")]
    c["think_open"] = pre[pre.index(c["assistant_prefix"]) + len(c["assistant_prefix"]):]
    # The thought channel's close ends where the turn's content or calls start: Gemma 4's own templates render the
    # calls and their results first and the content after them (content_after_calls), some fine-tunes' the content first.
    c["think_close"] = mid[mid.index("REASONPROBE") + len("REASONPROBE"):].split("<|tool_call>")[0]
    content_after = agent.index("ASSTPROBE1") > agent.index("<|tool_call>")
    if content_after:
        c["content_after_calls"] = True
    c["think_end"] = c["think_close"].strip()
    c["history_think"], c["history_think_scope"] = "nonempty", "after_last_query"
    c["starts_in_reasoning"] = False  # the model opens the thought channel itself (output state 3 detects it)
    c["tool_decl_open"], c["tool_decl_close"] = "<|tool>", "<tool|>"
    c["call_marker"] = "<|tool_call>"
    c["tool_response_open"] = "<|tool_response>"
    c["tool_item_prefix"], c["tool_value_open"], c["tool_item_suffix"] = "<|tool_response>response:", "{value:", "}<tool_response|>"
    # Unused generic fields (build.py substitutes them).
    for k in ("tools_prefix", "tools_suffix", "tool_line_prefix", "tool_separator", "tools_system_separator",
              "tool_turn_prefix", "tool_turn_suffix", "content_call_separator", "call_separator"):
        c[k] = ""
    c["tools_after_system"], c["tools_function_only"] = True, True
    c["terminal"] = c["suffix"].strip()
    # Structural tokens control.loom must see in the decoded output (loom-serve strips special tokens).
    c["nonspecial_tokens"] = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", '<|"|>']
    expect = {"tool declaration": T.render([{"role": "user", "content": "U"}], tools=TOOLS[:1]),
              "tool call": agent}
    answered = g4_call(CALL1) + c["tool_item_prefix"] + "get_weather{value:" + G4_Q + "TOOLPROBE1" + G4_Q + c["tool_item_suffix"]
    want = {"tool declaration": "<|tool>" + g4_declaration(TOOLS[0]) + "<tool|>",
            "tool call": answered + "ASSTPROBE1" if content_after else "ASSTPROBE1" + answered}
    for k, v in want.items():
        if v not in expect[k]:
            raise ProbeError(f"gemma4 {k} syntax differs from the template: {v!r} not in {expect[k]!r}")
    return c, ["gemma4 format: look-ahead turn closes, tool responses inside the model turn, custom tool syntax"]


def g4_none_spelling(T, chat, msgs, tools, kw):
    """True when the render differs from simulate() only in null argument values: Gemma 4 templates before
    format_argument's `argument is none` case print None the way the Jinja runtime stringifies it."""
    ref = T.render(msgs, tools=tools, gen=True, **kw)
    got = simulate(chat, msgs, tools, gen=True, enable_thinking=kw.get("enable_thinking"))
    got = re.sub(r"(?<=[:\[,])null(?=[,\]}])", "None", got)
    return "None" in ref and got in (ref, ref + chat["think_open"])


def verify(template_text, chat, bos="", eos=""):
    """Returns [(name, ok, detail)]: template render vs simulate() for each conversation."""
    if chat.get("call_format") == "harmony":
        return harmony_verify(template_text, chat, bos, eos)
    if chat.get("call_format") == "atem":
        return atem_verify(template_text, chat, bos, eos)
    T = Template(template_text, bos, eos)
    results = []
    extra = [("typed arguments", [{"role": "user", "content": "Typed"}, calls_msg("", [TYPED_CALL, CALL2], reasoning="R"),
                                   {"role": "tool", "tool_call_id": "call_0", "content": "ok"}], TOOLS)] \
        if chat["call_format"] == "pythonic" else \
        [("typed arguments", [{"role": "user", "content": "Typed"}, calls_msg("", [TYPED_CALL]),
                              {"role": "tool", "tool_call_id": "call_0", "content": 'say "hi"\n\tback\\slash é'}], TOOLS)] \
        if chat["call_format"] == "json" else []
    if chat.get("tools_format") == "xml":
        extra.append(("typed tool declarations", [{"role": "user", "content": "Edit it"}], TYPED_TOOLS))
    if chat["think_open"]:
        extra.append(REASONING_HISTORY)
    for name, msgs, tools in CONVERSATIONS + extra + (GEMMA4_CONVERSATIONS if chat.get("format") == "gemma4" else []):
        for kw in ({},) if chat["thinking"] != "toggle" else ({"enable_thinking": True}, {"enable_thinking": False}):
            label = name + (f" (enable_thinking={kw['enable_thinking']})" if kw else "")
            try:
                r = compare(T, chat, label, msgs, tools, kw)
                if r[1] is False and chat.get("format") == "gemma4" and g4_none_spelling(T, chat, msgs, tools, kw):
                    r = (label, None, "the template prints a null argument as its runtime's None (jinja2 'None', "
                                      "llama.cpp ''); Loom writes null, as the current Gemma 4 templates do")
                results.append(r)
            except ProbeError as e:
                results.append((label, None, f"template refuses: {e}"))
        # Every other reasoning effort the template's instructions support (the default is covered above).
        table = chat.get("reasoning_instructions") or {}
        for effort in [e for e in table if e != chat.get("reasoning_effort_default")]:
            label = f"{name} (reasoning_effort={effort})"
            try:
                results.append(compare(T, chat, label, msgs, tools, {"reasoning_effort": effort}))
            except ProbeError as e:
                results.append((label, None, f"template refuses: {e}"))
    return results


def compare(T, chat, label, msgs, tools, kw):
    """(label, ok, detail): the template's render with kw vs simulate()."""
    if chat.get("call_format") == "none" and any(m["role"] == "tool" or m.get("tool_calls") for m in msgs):
        return label, None, "tool calling unsupported (the template ignores tools): not modeled"
    ref = T.render(msgs, tools=None if chat.get("tools_unsupported") else tools, gen=True, **kw)
    effort = {"reasoning_effort": kw["reasoning_effort"]} if "reasoning_effort" in kw else {}   # kits may wrap simulate()
    got = simulate(chat, msgs, tools, gen=True, enable_thinking=kw.get("enable_thinking"), **effort)
    # The thinking prompt may deliberately append think_open.
    if got != ref and chat["thinking"] != "never" and got.endswith(chat["think_open"]) and got[:-len(chat["think_open"])] == ref:
        return label, True, "exact except the deliberate think_open in the generation prompt"
    # ... or the whole generation prompt, for a template that has none (Inkling: the model writes its own turn header)
    if got != ref and chat.get("generation_prefill") and got == ref + chat["generation_prompt"]:
        return label, True, "exact except the deliberate generation prompt (prefilled turn header + think_open)"
    if got == ref:
        return label, True, "exact"
    k = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
    return label, False, f"differs at byte {k}: loom {got[max(0, k - 40):k + 60]!r} vs template {ref[max(0, k - 40):k + 60]!r}"


def raw_alternatives(chat, message, finished, thinking=None, prompt=None):
    """Benchmark hook (agent_golden.py): every raw text consistent with a parsed reply, the default first. A model
    may write chat.call_prefix_token (Llama 3.1: <|python_tag|>) before its JSON call; the reply's channels don't
    say whether it did, so both spellings are offered. [] when there is no such ambiguity."""
    if chat.get("call_format") == "harmony":
        return harmony_raw_alternatives(chat, message, finished, thinking, prompt)
    if chat.get("call_format") == "atem":
        return atem_raw_alternatives(chat, message, finished, thinking, prompt)
    calls = render_calls(chat, message.get("tool_calls") or [])
    if not (calls and chat.get("call_prefix_token")):
        return []
    content = message.get("content") or ""
    base = content + (chat["content_call_separator"] if content else "") + calls
    return [base, content + chat["call_prefix_token"] + calls]


def thinking_never(chat):
    """The block with thinking off, for a model whose template renders reasoning in history (so derive() reads it as
    thinking "always") but which never reasons (Qwen3-*-Instruct-2507): its replies would otherwise land in the
    reasoning channel. The template's own generation prompt, without the deliberate think_open. the smoke test
    decides this from the model's behavior (a reply that ends without think_close); a template can't tell it from
    models that do always think (Flint, Jan-v1)."""
    chat = dict(chat)
    prompt, think_open = chat["generation_prompt"], chat.get("think_open", "")
    if think_open and prompt.endswith(think_open):
        prompt = prompt[:-len(think_open)]
    chat.update(thinking="never", thinking_default=False, starts_in_reasoning=False,
                generation_prompt=prompt, generation_prompt_plain=prompt)
    return chat


# ---- Inkling message format (inkling2) -------------------------------------------------------
# Every message is <|message_ROLE|><|content_KIND|>TEXT<|end_message|>; an assistant turn is a thinking message and a
# text message, then <|content_model_end_sampling|> (the stop token). The template has no generation prompt: the model
# writes <|message_model|><|content_thinking|> itself, and Loom prefills it (starts_in_reasoning; the generation prompt
# is the turn header + think_open, chat.generation_prefill). Reasoning ends at <|end_message|> (kept visible,
# nonspecial_tokens); the answer's own <|end_message|> is cut as the call marker of a chat-only block (parse_tools
# drops it). A "Thinking effort level: X" system message follows the system message: reasoning instructions with
# reasoning_after_system. Tools (tool_declare JSON, <|content_invoke_tool_json|> calls) are not modeled.
def is_inkling(template_text):
    return all(s in template_text for s in ("<|message_model|>", "<|content_model_end_sampling|>", "Thinking effort level"))


def inkling_chat(T):
    head = lambda **kw: (lambda r: r[:r.index("USERPROBE1")])(T.render([{"role": "user", "content": "USERPROBE1"}], **kw))
    prefix, user_prefix, end = "<|message_system|><|content_text|>", "<|message_user|><|content_text|>", "<|end_message|>"
    cut = lambda h: h[len(prefix):len(h) - len(end + user_prefix)]
    table = {}
    for e in EFFORT_LEVELS:
        try:
            table[e] = cut(head(reasoning_effort=e))
        except ProbeError:
            pass
    table.pop("none", None)   # effort 0 may answer without thinking: the prefilled thinking header would force it
    default = next(e for e in sorted(table, key=EFFORT_LEVELS.get, reverse=True) if table[e] == cut(head()))
    return dict(CHAT_ONLY,
                bos="", system_prefix=prefix, suffix=end, user_prefix=user_prefix,
                assistant_prefix="<|message_model|>", assistant_suffix=end + "<|content_model_end_sampling|>",
                default_system="", trim_content=False,
                think_open="<|content_thinking|>", think_close=end + "<|message_model|><|content_text|>",
                think_empty="<|content_text|>", history_think="always", history_think_scope="all",
                generation_prompt="<|message_model|><|content_thinking|>", generation_prompt_plain="<|message_model|><|content_thinking|>",
                generation_prefill=True, thinking="always", thinking_default=True, starts_in_reasoning=True, think_end=end,
                reasoning_instructions=table, reasoning_effort_default=default,
                reasoning_separator=end + prefix, reasoning_after_system=True,
                terminal="<|content_model_end_sampling|>", nonspecial_tokens=[end], call_marker=end,
                tools_unsupported="the Inkling chat template renders no tool definitions or tool calls")


# ---- OpenAI harmony channel format (call_format "harmony", gpt-oss) ----------------------------
# Template: the gpt-oss GGUF's chat template (unsloth/ggml-org/OpenAI). control.loom renders the whole
# conversation in chat_begin (chat/harmony.loom): the developer block holds the first system message and
# the tools as a TypeScript namespace, an assistant turn's rendering depends on later messages (the
# analysis before a call is dropped once a later final answer exists), and a tool result is framed with
# the name of the last call. reasoning_content plays the template's `thinking` (llama.cpp's gpt-oss
# handler copies it there and drops the content of call turns). This model mirrors chat/harmony.loom.
# Deliberate deviation: the system block's "Current date: <strftime_now>" line is never rendered (the
# control program has no clock; verify() renders the template without it).
# Tool schemas: properties of type string (enum, nullable), number/integer, boolean, a type list, arrays of
# those, objects of those (one level), anything else "any"; descriptions and defaults as the template
# prints them. Deeper schemas and oneOf render here (and in control.loom) as "any" / one level only.
HARMONY_SYSTEM = ("You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\n"
                  "Reasoning: {effort}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.")
HARMONY_TOOLS_NOTE = "\nCalls to these tools must go to the commentary channel: 'functions'."
HARMONY_GENERATION = "<|start|>assistant"
HARMONY_EFFORTS = ("low", "medium", "high")
HARMONY_NESTED = "\n" + " " * 16   # the template's whitespace before a nested object's member types


def is_harmony(template_text):
    return all(s in template_text for s in ("<|channel|>analysis<|message|>", "<|call|>", "render_tool_namespace"))


def harmony_chat(template_text=None, bos="", eos=""):
    """The chat block of the harmony format: chat/harmony.loom renders and parses everything; the generic fields
    describe it for the benchmark scripts and the card (and drive gen_llm's stop-token restore). With TEMPLATE_TEXT,
    what the template's own spelling changes (harmony_variant), present only when it differs from the gpt-oss one."""
    chat = harmony_base()
    notes = ["OpenAI harmony channel format: chat/harmony.loom renders the conversation (no 'Current date' line)"]
    if template_text:
        harmony_variant(Template(template_text, bos, eos), chat, notes)
    return chat, notes


def harmony_variant(T, chat, notes):
    """The template's system block (model identity, knowledge cutoff: llm-jp-4's 'You are LLM-jp-4, ...'), and what
    OpenAI's original gpt-oss template does unlike the Unsloth-fixed one (gpt-oss-safeguard, gpt-oss fine-tunes,
    llm-jp-4): '\\n\\n' after the developer instructions even without tools (harmony_instructions_close), tool results
    as JSON strings (tool_content_json), an earlier answer that had reasoning in the final channel
    (harmony_history_final)."""
    T.t.environment.globals["strftime_now"] = lambda fmt: "@@DATE@@"
    msgs = lambda *m: _h_template_messages(list(m))
    user = {"role": "user", "content": "USERPROBE1"}
    system_open, developer_open = "<|start|>system<|message|>", "<|start|>developer<|message|>"

    def block(r, open_):
        if open_ not in r:
            raise ProbeError(f"harmony: no {open_!r} block: {r[:200]!r}")
        return between(r, open_, "<|end|>").replace("Current date: @@DATE@@\n", "")

    sys_block = block(T.render(msgs(user), gen=True, reasoning_effort="medium"), system_open)
    if sys_block.count("Reasoning: medium") != 1:
        raise ProbeError(f"harmony: the system block does not state the reasoning effort once: {sys_block!r}")
    head, tail = sys_block.split("Reasoning: medium")
    system = head + "Reasoning: {effort}" + tail
    if system != HARMONY_SYSTEM:
        chat["harmony_system"], chat["default_system"] = system, system.format(effort="medium")
        notes.append(f"harmony system block {head[:60]!r}... (harmony_system)")
    with_tools = block(T.render(msgs(user), tools=TOOLS, gen=True, reasoning_effort="medium"), system_open)
    if not with_tools.startswith(sys_block):
        raise ProbeError(f"harmony: tools change the system block beyond a closing note: {with_tools!r}")
    if with_tools[len(sys_block):] != HARMONY_TOOLS_NOTE:
        chat["harmony_tools_note"] = with_tools[len(sys_block):]
    instructions = "# Instructions\n\nSYSPROBE"
    dev = block(T.render(msgs({"role": "system", "content": "SYSPROBE"}, user), gen=True), developer_open)
    if not dev.startswith(instructions):
        raise ProbeError(f"harmony: unexpected developer block: {dev!r}")
    close = dev[len(instructions):]
    dev_tools = block(T.render(msgs({"role": "system", "content": "SYSPROBE"}, user), tools=TOOLS, gen=True), developer_open)
    if not dev_tools.startswith(instructions + (close or "\n\n") + "# Tools\n\n"):
        raise ProbeError(f"harmony: developer instructions and tools joined as {dev_tools[:200]!r} (not modeled)")
    if close:
        chat["harmony_instructions_close"] = close
        notes.append(f"developer instructions close with {close!r} even without tools (harmony_instructions_close)")
    result = T.render(msgs(user, calls_msg("", [CALL1]), {"role": "tool", "tool_call_id": "call_0", "content": "TOOLPROBE1"}), tools=TOOLS)
    if '"TOOLPROBE1"' in result:
        chat["tool_content_json"] = True
        notes.append("tool results are printed as JSON strings")
    early = T.render(msgs(user, {"role": "assistant", "content": "ASSTPROBE1", "reasoning_content": "REASONPROBE"},
                          {"role": "user", "content": "USERPROBE2"}), gen=True)
    if "<|channel|>final<|message|>ASSTPROBE1" in early:
        chat["harmony_history_final"] = True
        notes.append("an earlier answer with reasoning renders in the final channel, its reasoning dropped (harmony_history_final)")


def harmony_base():
    return {
        "bos": "", "system_prefix": "<|start|>system<|message|>", "suffix": "<|end|>", "user_prefix": "<|start|>user<|message|>",
        "assistant_prefix": "<|start|>assistant<|channel|>final<|message|>",
        "default_system": HARMONY_SYSTEM.format(effort="medium"), "trim_content": False,
        "think_open": "<|channel|>analysis<|message|>", "think_close": "<|end|>",
        "history_think": "nonempty", "history_think_scope": "all",
        "generation_prompt": HARMONY_GENERATION, "generation_prompt_plain": HARMONY_GENERATION,
        "thinking": "always", "thinking_default": True, "starts_in_reasoning": False, "think_end": "<|end|>",
        "reasoning_instructions": {e: e for e in HARMONY_EFFORTS}, "reasoning_effort_default": "medium", "reasoning_separator": "",
        "terminal": "<|return|>",
        "nonspecial_tokens": ["<|start|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|end|>"],
        "tools_function_only": True, "tools_prefix": "", "tools_suffix": "", "tools_after_system": True,
        "tools_system_separator": "\n\n", "tool_line_prefix": "\n",
        "call_format": "harmony", "base_call_format": "hermes",
        "tool_turn_prefix": "", "tool_item_prefix": "<|call|><|start|>functions.", "tool_item_suffix": "<|end|>", "tool_turn_suffix": "",
        "content_call_separator": "", "call_separator": "", "call_marker": " to=functions.",
        "stop_after_calls": "<|call|>", "stop_after_answer": "<|end|>",
        "_note": "OpenAI harmony channel format: control.loom renders the whole conversation in chat_begin (chat/harmony.loom); "
                 "the generic fields are informational. No 'Current date' line (deliberate).",
    }


def _h_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")


_H_PRIM = {"string": "string", "number": "number", "integer": "number", "boolean": "boolean"}


def _h_prim(spec):
    """A property type the template renders without recursion (control.loom's @h_prim)."""
    t = spec.get("type")
    if isinstance(t, list) and t:
        return " | ".join(str(x) for x in t) if len(t) > 1 else str(t[0])
    if spec.get("oneOf"):
        return "any"
    if t == "array":
        it = spec.get("items")
        if not it:
            return "any[]" + (" | null" if spec.get("nullable") else "")
        it_t = it.get("type") if isinstance(it, dict) else None
        base = (_H_PRIM[it_t] + "[]") if it_t in _H_PRIM else "any[]"
        return base + (" | null" if spec.get("nullable") else "")
    if t == "string":
        if spec.get("enum"):
            return '"' + '" | "'.join(spec["enum"]) + '"'
        return "string" + (" | null" if spec.get("nullable") else "")
    if t in _H_PRIM:
        return _H_PRIM[t]
    if t == "object":
        return "object"
    return "any"


def _h_type(spec):
    """render_typescript_type for a top-level parameter (control.loom's @h_type): objects one level deep."""
    if spec.get("type") == "object" and not isinstance(spec.get("type"), list):
        props = spec.get("properties")
        if not props:
            return "object"
        req = spec.get("required") or []
        return "{\n" + ", ".join(n + ("" if n in req else "?") + ": " + HARMONY_NESTED + _h_prim(p) for n, p in props.items()) + "}"
    return _h_prim(spec)


def _h_tools(tools):
    out = "## functions\n\nnamespace functions {\n\n"
    for t in tools:
        fn = t.get("function", t)
        out += "// " + (fn.get("description") or "") + "\n" + "type " + fn["name"] + " = "
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        if props:
            req = params.get("required") or []
            out += "(_: {\n"
            for n, p in props.items():
                if p.get("description"):
                    out += "// " + p["description"] + "\n"
                out += n + ("" if n in req else "?") + ": " + _h_type(p)
                if "default" in p:
                    if p.get("enum"):
                        out += ", // default: " + str(p["default"])
                    elif p.get("oneOf"):
                        out += "// default: " + str(p["default"])
                    else:
                        out += ", // default: " + json.dumps(p["default"], ensure_ascii=False)
                out += ",\n"
            out += "}) => any;\n\n"
        else:
            out += "() => any;\n\n"
    return out + "} // namespace functions"


def _h_args(args):
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def harmony_simulate(chat, messages, tools=None, gen=False, enable_thinking=None, reasoning_effort=None):
    effort = reasoning_effort if reasoning_effort in HARMONY_EFFORTS else chat.get("reasoning_effort_default", "medium")
    note = chat.get("harmony_tools_note", HARMONY_TOOLS_NOTE) if tools else ""
    out = "<|start|>system<|message|>" + chat.get("harmony_system", HARMONY_SYSTEM).format(effort=effort) + note + "<|end|>"
    loop = messages
    dev = ""
    if messages and messages[0]["role"] in ("system", "developer"):
        dev, loop = _h_text(messages[0].get("content")), messages[1:]
    close = chat.get("harmony_instructions_close", "")
    if dev or tools:
        out += "<|start|>developer<|message|>" + ("# Instructions\n\n" + dev + close if dev else "")
        if tools:
            out += ("\n\n" if dev and not close else "") + "# Tools\n\n" + _h_tools(tools)
        out += "<|end|>"
    last_call = None
    for i, m in enumerate(loop):
        role = m["role"]
        thinking = m.get("reasoning_content") if isinstance(m.get("reasoning_content"), str) else None
        if role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                future_final = any(f["role"] == "assistant" and not f.get("tool_calls") for f in loop[i + 1:])
                content = None if thinking is not None else _h_text(m.get("content"))   # llama.cpp drops it
                if content and not future_final:
                    out += "<|start|>assistant<|channel|>analysis<|message|>" + content + "<|end|>"
                elif thinking and not future_final:
                    out += "<|start|>assistant<|channel|>analysis<|message|>" + thinking + "<|end|>"
                fn = calls[0].get("function", calls[0])
                out += ("<|start|>assistant to=functions." + fn["name"] + "<|channel|>commentary json<|message|>"
                        + _h_args(fn["arguments"]) + "<|call|>")
                last_call = fn["name"]
            elif thinking is not None and not chat.get("harmony_history_final"):   # the content in the analysis channel
                out += "<|start|>assistant<|channel|>analysis<|message|>" + _h_text(m.get("content")) + "<|end|>"
                last_call = None
            else:
                out += "<|start|>assistant<|channel|>final<|message|>" + _h_text(m.get("content")) + "<|end|>"
                last_call = None
        elif role == "tool":
            c = m.get("content")
            text = json.dumps(c, ensure_ascii=False) if not isinstance(c, str) or chat.get("tool_content_json") else c
            out += "<|start|>functions." + (last_call or "") + " to=assistant<|channel|>commentary<|message|>" + text + "<|end|>"
        elif role == "user":
            out += "<|start|>user<|message|>" + _h_text(m.get("content")) + "<|end|>"
    if gen:
        out += HARMONY_GENERATION
    return out


def harmony_render_calls(tool_calls):
    """A call turn's calls as the model writes them (after the generation prompt): the first call only, as the
    template renders it (the model emits one call per turn and stops at <|call|>)."""
    if not tool_calls:
        return ""
    fn = tool_calls[0].get("function", tool_calls[0])
    return "<|channel|>commentary to=functions." + fn["name"] + " <|constrain|>json<|message|>" + _h_args(fn["arguments"])


def _harmony_raw(chat, message, finished, thinking=None, prompt=None):
    """The model's raw output after "<|start|>assistant" rebuilt from the parsed channels (greedy llama.cpp
    output shape: analysis, then the final answer or a commentary call)."""
    reasoning = message.get("reasoning_content")
    content = message.get("content") or ""
    calls = message.get("tool_calls") or []
    text = "<|channel|>analysis<|message|>" + reasoning if reasoning is not None else ""
    if calls:
        return text + ("<|end|><|start|>assistant" if reasoning is not None else "") + harmony_render_calls(calls)
    if content or finished:
        text += ("<|end|><|start|>assistant" if reasoning is not None else "") + "<|channel|>final<|message|>" + content
    return text


def harmony_raw_alternatives(chat, message, finished, thinking=None, prompt=None):
    """Every raw text consistent with the parsed channels: a call header may carry the recipient before the
    channel (the template's spelling), and without <|constrain|>."""
    raw = _harmony_raw(chat, message, finished, thinking, prompt)
    calls = message.get("tool_calls") or []
    if not calls:
        return [raw]
    fn = calls[0].get("function", calls[0])
    a = f"<|channel|>commentary to=functions.{fn['name']} <|constrain|>json<|message|>"
    alts = [raw.replace(a, f" to=functions.{fn['name']}<|channel|>commentary <|constrain|>json<|message|>"),
            raw.replace(a, f" to=functions.{fn['name']}<|channel|>commentary json<|message|>"),
            raw.replace(a, f"<|channel|>commentary to=functions.{fn['name']}<|message|>")]
    return [raw] + [x for x in alts if x != raw]


HARMONY_SCHEMA_TOOLS = [
    {"type": "function", "function": {"name": "lookup", "description": "Typed parameters.", "parameters": {"type": "object", "properties": {
        "q": {"type": "string", "description": "The query"}, "n": {"type": "integer", "default": 3},
        "mode": {"type": "string", "enum": ["fast", "exact"], "default": "fast"}, "tags": {"type": "array", "items": {"type": "string"}},
        "opts": {"type": "object", "properties": {"limit": {"type": "number"}, "deep": {"type": "boolean"}}, "required": ["limit"]},
        "note": {"type": "string", "nullable": True}, "either": {"type": ["string", "number"]}, "free": {},
        "flag": {"type": "boolean", "default": False}, "ratio": {"type": "number", "default": 0.5}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "ping", "description": "No parameters.", "parameters": {"type": "object", "properties": {}}}},
]
HARMONY_CONVERSATIONS = [
    ("system + reasoning history", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "One"},
                                    {"role": "assistant", "content": "Two", "reasoning_content": "Think."},
                                    {"role": "user", "content": "Three"}], None),
    ("content parts", [{"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]}], None),
    ("schema types", [{"role": "user", "content": "x"}], HARMONY_SCHEMA_TOOLS),
    ("full agent turn", [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Weather in Paris?"},
                         calls_msg("", [{"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}], reasoning="Need the tool."),
                         {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp\": 18}"},
                         {"role": "assistant", "content": "It is 18.", "reasoning_content": "Answer."},
                         {"role": "user", "content": "Thanks"}], TOOLS),
    ("call with content, no reasoning", [{"role": "user", "content": "Weather?"},
                                         calls_msg("Let me check.", [CALL1]), {"role": "tool", "tool_call_id": "call_0", "content": "ok"}], TOOLS),
]


def _h_template_messages(msgs, object_arguments=False):
    """The messages as llama.cpp's gpt-oss handler hands them to the template: reasoning_content -> thinking,
    a call turn with reasoning loses its content; text parts joined (the template concatenates strings); with
    OBJECT_ARGUMENTS, string call arguments parsed to objects (llama.cpp's requires_object_arguments)."""
    out = []
    for m in msgs:
        m = dict(m)
        if isinstance(m.get("content"), list):
            m["content"] = _h_text(m["content"])
        if isinstance(m.get("reasoning_content"), str):
            m["thinking"] = m.pop("reasoning_content")
            if m.get("tool_calls"):
                m.pop("content", None)
        if object_arguments and m.get("tool_calls"):
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                               if isinstance(c.get("function", {}).get("arguments"), str) else c for c in m["tool_calls"]]
        out.append(m)
    return out


def requires_object_arguments(T):
    """llama.cpp's capability probe (minja requires_object_arguments): a template that prints string call arguments
    other than verbatim (OpenAI's gpt-oss: arguments|tojson) is handed them parsed to objects."""
    def render(arguments):
        call = calls_msg("", [{"name": "ipython", "arguments": arguments}])
        try:
            return T.raw([{"role": "user", "content": "Hey"}, call], tools=TOOLS)
        except (ProbeError, TypeError, jinja2.TemplateError):
            return ""
    needle = '"argument_needle":'
    return needle not in render('{"argument_needle": "x"}') and needle in render({"argument_needle": "x"})


def harmony_verify(template_text, chat, bos="", eos=""):
    T = Template(template_text, bos, eos)
    T.t.environment.globals["strftime_now"] = lambda fmt: "@@DATE@@"
    object_arguments = requires_object_arguments(T)
    results = []
    for name, msgs, tools in CONVERSATIONS + HARMONY_CONVERSATIONS:
        for effort in (None,) + tuple(e for e in HARMONY_EFFORTS if e != chat.get("reasoning_effort_default")):
            label = name + (f" (reasoning_effort={effort})" if effort else "")
            try:
                kw = {"reasoning_effort": effort} if effort else {}
                ref = T.render(_h_template_messages(msgs, object_arguments), tools=tools, gen=True, **kw).replace("Current date: @@DATE@@\n", "")
            except ProbeError as e:
                results.append((label, None, f"template refuses: {e}"))
                continue
            got = simulate(chat, msgs, tools, gen=True, reasoning_effort=effort)
            if got == ref:
                results.append((label, True, "exact (no 'Current date' line)"))
            else:
                k = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
                results.append((label, False, f"differs at byte {k}: loom {got[max(0, k - 40):k + 60]!r} vs template {ref[max(0, k - 40):k + 60]!r}"))
    return results


# ---- Muse Glimmer ATEM channel format (call_format "atem") -------------------------------
# Template: chat_template.jinja of unsloth/Muse-Glimmer-30B. control.loom renders the whole
# conversation in chat_begin (a tool result needs the name of the call it answers, found by
# tool_call_id in an earlier message), so this model mirrors chat_begin + chat_end.
# Deliberate deviation: the template's optional "Current date: <strftime_now>" line in the
# default system block is never rendered (verify() renders the template without strftime_now).
ATEM_TOOL_HEAD = ("In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
                  'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
                  '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n'
                  "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
                  "Here are the functions available in JSONSchema format:\n// Tool metadata\n")
ATEM_TOOL_TAIL = ("\n\nHere's an example of how to call a function in the tool set:\n"
                  "(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\n"
                  "to=example_tool_name.example_function_name\n\n"
                  '<atem:function_calls>\n<atem:invoke name="example_tool_name.example_function_name">\n'
                  '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
                  '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
                  "</atem:invoke>\n</atem:function_calls>")
ATEM_DEFAULT_SYSTEM = "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04."
ATEM_REASONING = "\n\nReasoning strength: high."
ATEM_GENERATION = "<|start|>assistant"


def _atem_content(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c if p.get("type") == "text")


def _atem_namespaces(tools):
    seen = []
    for t in tools or []:
        ns = t.get("function", t)["name"].split(".")[0]
        if ns not in seen:
            seen.append(ns)
    return seen


def _atem_system_meta(tools):
    out = ATEM_REASONING
    if tools:
        out += "\n\n" + ATEM_TOOL_HEAD
        out += "".join('{"name": ' + json.dumps(ns, ensure_ascii=False) + ', "description": ""}\n' for ns in _atem_namespaces(tools))
        out += "// Function schemas"
        for t in tools:
            fn = t.get("function", t)
            out += ("\n{\"name\": " + json.dumps(fn["name"], ensure_ascii=False) + ", \"description\": "
                    + json.dumps(fn.get("description"), ensure_ascii=False) + ", \"parameters\": "
                    + json.dumps(fn.get("parameters"), ensure_ascii=False) + "}")
        out += ATEM_TOOL_TAIL
    rec = ['"self"'] + ['"' + ns + '.*"' for ns in _atem_namespaces(tools)] + ['"user"']
    return out + "\n\n# Valid recipients: " + ", ".join(rec) + ".<|eot|>"


def _atem_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def atem_call(name, args):
    args = json.loads(args) if isinstance(args, str) else args
    return ('<atem:function_calls>\n<atem:invoke name="' + name + '">\n'
            + "".join('<atem:parameter name="' + k + '">' + _atem_value(v) + "</atem:parameter>\n" for k, v in args.items())
            + "</atem:invoke>\n</atem:function_calls>")


def atem_simulate(chat, messages, tools=None, gen=False, enable_thinking=None):
    out = chat.get("bos", "")
    if not any(m["role"] == "system" for m in messages):
        out += "<|start|>system<|message|>" + ATEM_DEFAULT_SYSTEM + _atem_system_meta(tools)
    for i, m in enumerate(messages):
        role = m["role"]
        nxt = messages[i + 1]["role"] if i + 1 < len(messages) else None
        if role == "system":
            out += "<|start|>system<|message|>" + _atem_content(m.get("content")) + _atem_system_meta(tools)
        elif role == "user":
            out += "<|start|>user<|message|>" + _atem_content(m.get("content")) + "<|eot|>"
        elif role == "tool":
            name = m.get("name")
            if not name:
                tcid = m.get("tool_call_id")
                name = tcid or ""
                for o in messages:
                    for tc in o.get("tool_calls") or []:
                        if tcid is not None and tc.get("id") == tcid:
                            name = tc["function"]["name"]
            out += ("<|start|>tool " + name + '<|message|><tool_output name="' + name + '">\n'
                    + _atem_content(m.get("content")) + "\n</tool_output><|eot|>")
        elif role == "assistant":
            if m.get("reasoning_content"):
                out += "<|start|>assistant to=self<|message|>" + m["reasoning_content"] + "<|eom|>"
            calls = m.get("tool_calls") or []
            if calls:
                out += render_calls(chat, calls) + ("<|eom|>" if nxt == "assistant" else "<|eot|>")
            else:
                out += "<|start|>assistant to=user<|message|>" + _atem_content(m.get("content")) + "<|eot|>"
    if gen:
        out += ATEM_GENERATION
    return out


def atem_render_calls(tool_calls):
    return "".join(("<|eom|>" if j else "") + "<|start|>assistant to=" + c["function"]["name"] + "<|message|>"
                   + atem_call(c["function"]["name"], c["function"]["arguments"]) for j, c in enumerate(tool_calls))


def atem_raw_from_chat(chat, message, finished, thinking=None, prompt=None):
    """The model's raw output after the generation prompt "<|start|>assistant", rebuilt from the
    parsed channels. Ambiguity: the model closes reasoning with "<|eom|>" before a tool call but
    starts the to=user answer header directly (no <|eom|>), as greedy llama.cpp output shows."""
    reasoning = message.get("reasoning_content")
    content = message.get("content") or ""
    calls = atem_render_calls(message.get("tool_calls") or [])
    if reasoning is None:
        return calls[len(ATEM_GENERATION):] if calls else " to=user<|message|>" + content
    text = " to=self<|message|>" + reasoning
    if calls:
        return text + "<|eom|>" + calls
    if content or finished:
        text += "<|start|>assistant to=user<|message|>" + content
    return text


def atem_raw_alternatives(chat, message, finished, thinking=None, prompt=None):
    """Every raw text consistent with the parsed channels: the model may or may not write <|eom|>
    between its reasoning and the to=user answer header (both occur in greedy llama.cpp output)."""
    raw = atem_raw_from_chat(chat, message, finished, thinking, prompt)
    alt = raw.replace("<|start|>assistant to=user<|message|>", "<|eom|><|start|>assistant to=user<|message|>", 1)
    return [raw] + ([alt] if alt != raw else [])


ATEM_CONVERSATIONS = [
    ("system + reasoning history", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "One"},
                                    {"role": "assistant", "content": "Two", "reasoning_content": "Think."},
                                    {"role": "user", "content": "Three"}], None),
    ("tool name field + content parts", [{"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]},
                                         calls_msg("", [CALL1]), {"role": "tool", "name": "get_weather", "content": "ok"}], TOOLS),
    ("typed arguments", [{"role": "user", "content": "Typed"}, calls_msg("", [TYPED_CALL, CALL2], reasoning="R"),
                         {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
                         {"role": "tool", "tool_call_id": "call_1", "content": "ok2"}], TOOLS),
    ("namespaced tools", [{"role": "user", "content": "x"}], [
        {"type": "function", "function": {"name": "web.search", "description": "S", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "web.open", "description": "O", "parameters": {"type": "object", "properties": {}}}},
        TOOLS[0]]),
    ("full agent turn", [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Weather in Paris?"},
                         calls_msg("", [{"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}], reasoning="Need the tool."),
                         {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp\": 18}"},
                         {"role": "assistant", "content": "It is 18.", "reasoning_content": "Answer."},
                         {"role": "user", "content": "Thanks"}], TOOLS),
]


def atem_verify(template_text, chat, bos="", eos=""):
    T = Template(template_text, bos, eos)
    T.t.environment.globals.pop("strftime_now", None)   # no "Current date" line (deliberate)
    results = []
    for name, msgs, tools in CONVERSATIONS + ATEM_CONVERSATIONS:
        try:
            # the template wants dict arguments; Loom gets OpenAI JSON strings (simulate accepts both)
            tm = [dict(m, tool_calls=[dict(tc, function=dict(tc["function"], arguments=json.loads(tc["function"]["arguments"])
                   if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"])) for tc in m["tool_calls"]])
                  if m.get("tool_calls") else m for m in msgs]
            ref = T.render(tm, tools=tools, gen=True)
        except ProbeError as e:
            results.append((name, None, f"template refuses: {e}"))
            continue
        got = simulate(chat, msgs, tools, gen=True)
        if got == ref:
            results.append((name, True, "exact"))
        else:
            k = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
            results.append((name, False, f"differs at byte {k}: loom {got[max(0, k - 40):k + 60]!r} vs template {ref[max(0, k - 40):k + 60]!r}"))
    return results


def raw_from_chat(chat, message, finished, thinking=None, prompt=None):
    """Benchmark hook (bench_common.Package.raw_from_chat, LOOM_KIT=this dir): the model's raw output rebuilt from a
    parsed reply, by the formats whose raw text the generic parts don't spell (harmony, atem, Gemma 4, Inkling)."""
    if chat.get("call_format") == "harmony":
        return _harmony_raw(chat, message, finished, thinking, prompt)
    if chat.get("call_format") == "atem":
        return atem_raw_from_chat(chat, message, finished, thinking, prompt)
    if chat.get("format") == "gemma4":
        return gemma4_raw_from_chat(chat, message, finished, thinking, prompt)
    if chat.get("generation_prefill"):   # Inkling: reasoning, then the answer as its own model message
        content = message.get("content") or ""
        text = (message.get("reasoning_content") or "")
        if content or finished:
            text += chat["think_close"] + content
        return text + (chat["think_end"] if finished else "")
    # every other format: loom-benchmark's own rebuild (bench_common.Package.raw_from_chat)
    on = chat.get("thinking_default", chat.get("starts_in_reasoning")) if thinking is None else thinking
    calls = render_calls(chat, message.get("tool_calls") or [])
    content = message.get("content") or ""
    answer = content + (chat["content_call_separator"] if content and calls else "") + calls
    if not (chat.get("starts_in_reasoning") and on):
        return answer
    end = chat.get("think_end", "</think>")
    text = message.get("reasoning_content") or ""
    if answer or finished:
        text += end + (chat["think_close"].split(end, 1)[1] if end in chat["think_close"] else "") + answer
    return text


def main():
    if len(sys.argv) > 3 and sys.argv[2] == "--never":
        # cfg.json's chat block with thinking off (thinking_never), kept only if it still verifies against the template.
        cfg = json.load(open(sys.argv[3]))
        chat = thinking_never(cfg["chat"])
        results = verify(load_template(sys.argv[1]), chat, chat.get("bos", ""))
        for name, ok, detail in results:
            print(("OK  " if ok else "SKIP" if ok is None else "FAIL"), name, "-", detail)
        if any(ok is False for _, ok, _ in results):
            sys.exit(1)
        cfg["chat"] = chat
        json.dump(cfg, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
        return
    text = load_template(sys.argv[1])
    bos = ""
    if sys.argv[1].endswith(".gguf"):
        import gguf_file
        r = gguf_file.read(sys.argv[1])
        if "tokenizer.ggml.bos_token_id" in r and "tokenizer.ggml.tokens" in r:
            bos = r.get("tokenizer.ggml.tokens")[r.get("tokenizer.ggml.bos_token_id")]
    if len(sys.argv) > 3 and sys.argv[2] == "--verify":
        # A hand-filled block (a format derive() can't model): verify cfg.json's chat block only.
        chat = json.load(open(sys.argv[3]))
        chat = chat.get("chat", chat)
        bad = 0
        for name, ok, detail in verify(text, chat, bos):
            bad += ok is False
            print(("OK  " if ok else "SKIP" if ok is None else "FAIL"), name, "-", detail)
        sys.exit(1 if bad else 0)
    chat, notes = derive(text, bos)
    for n in notes:
        print("note:", n)
    print(json.dumps(chat, indent=1, ensure_ascii=False))
    for name, ok, detail in verify(text, chat, bos):
        print(("OK  " if ok else "SKIP" if ok is None else "FAIL"), name, "-", detail)
    if len(sys.argv) > 2:
        json.dump(chat, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()


def gemma4_raw_from_chat(chat, message, finished, thinking=None, prompt=None):
    """raw_from_chat for Gemma 4: rebuild its raw output from Loom's channels.
    The model opens <|channel>thought\\n itself, except after tool results with thinking on, where the
    prompt ends with it. It closes reasoning with a bare <channel|> (the template re-renders it as
    "\\n<channel|>"); Loom's reasoning keeps every byte before it."""
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    calls = "".join(render_call(chat, t["function"]) for t in message.get("tool_calls") or [])
    answer = content + calls
    resumed = bool(prompt) and prompt.endswith(chat["think_open"])
    if not reasoning and not resumed:
        return answer
    text = ("" if resumed else chat["think_open"]) + reasoning
    if answer or finished:
        text += chat["think_end"] + answer
    return text
