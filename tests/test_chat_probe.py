"""chat_probe's template shapes on minimal templates of each family (the corpus gates cover the real ones)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loom_port", "generator"))
import chat_probe as cp  # noqa: E402

# Mistral v3 / Tekken: the system message opens the last user message.
MISTRAL = """{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content'] %}\
{%- set loop_messages = messages[1:] %}{%- else %}{%- set loop_messages = messages %}{%- endif %}{{- bos_token }}\
{%- for message in loop_messages %}{%- if message['role'] == 'user' %}\
{%- if loop.last and system_message is defined %}{{- '[INST]' + system_message + '\\n\\n' + message['content'] + '[/INST]' }}\
{%- else %}{{- '[INST]' + message['content'] + '[/INST]' }}{%- endif %}\
{%- elif message['role'] == 'assistant' %}{{- message['content'] + eos_token }}{%- endif %}{%- endfor %}"""

# GLM-4.5/4.6: thinking off appends '/nothink' to every user message.
GLM = """[gMASK]<sop>{%- for m in messages %}{%- if m.role == 'system' %}<|system|>\n{{ m.content }}\
{%- elif m.role == 'user' %}<|user|>\n{{ m.content }}\
{{- '/nothink' if (enable_thinking is defined and not enable_thinking and not m.content.endswith('/nothink')) else '' }}\
{%- elif m.role == 'assistant' %}<|assistant|>\n<think>{{ m.reasoning_content or '' }}</think>\n{{ m.content }}\
{%- endif %}{%- endfor %}\
{%- if add_generation_prompt %}<|assistant|>\n{{- '<think></think>\n' if (enable_thinking is defined and not enable_thinking) else '' }}\
{%- endif %}"""


def derived(template, bos="", eos=""):
    chat, notes = cp.derive(template, bos, eos)
    fails = [(name, why) for name, ok, why in cp.verify(template, chat, bos, eos) if ok is False]
    assert not fails, fails
    return chat


def test_system_in_last_user():
    chat = derived(MISTRAL, "<s>", "</s>")
    assert chat["system_in_last_user"] == "\n\n"
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "A"},
                {"role": "assistant", "content": "B"}, {"role": "user", "content": "C"}]
    assert cp.simulate(chat, messages) == "<s>[INST]A[/INST]B</s>[INST]S\n\nC[/INST]"


def test_user_think_off_marker():
    chat = derived(GLM)
    assert chat["user_think_off_marker"] == "/nothink"
    once = [{"role": "user", "content": "Hi/nothink"}]
    assert cp.simulate(chat, once, enable_thinking=False).count("/nothink") == 1


def test_template_that_never_reads_messages():
    with pytest.raises(cp.ProbeError, match="never reads the messages"):
        cp.derive("<im_start>user\n{prompt}<im_end>\n<im_start>assistant\n")
