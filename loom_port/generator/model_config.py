"""The typed view of cfg.json: ModelConfig (the model) and ChatBlock (its "chat" block).

inspect_gguf.py, inspect_safetensors.py and vision/add_vision.py check what they write; build.py checks what it reads. The fields
below are typed; any other key is kept as is in .extra (kit-specific geometry, provenance blocks), so to_dict() gives back
the same mapping, in the same order. Standard library only.

  ModelConfig.from_dict(cfg)   validates; raises ConfigError naming every field of the wrong type
  check(cfg)                   from_dict, for the writers
"""
import dataclasses
import typing
from typing import Optional, Union


class ConfigError(ValueError):
    pass


def _ok(v, t):
    if t is typing.Any:
        return True
    origin = typing.get_origin(t)
    if origin is Union:
        return any(_ok(v, a) for a in typing.get_args(t))
    if t is type(None):
        return v is None
    if t is float:   # a JSON number (config.json writes 1000000 for 1e6)
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t is int:
        return isinstance(v, int) and not isinstance(v, bool)
    return isinstance(v, origin or t)


def _check(cls, d, where):
    if not isinstance(d, dict):
        raise ConfigError(f"{where}: an object, not {type(d).__name__}")
    hints = {f.name: typing.get_type_hints(cls)[f.name] for f in dataclasses.fields(cls) if f.name not in ("extra", "keys")}
    bad = [f"{k} ({type(d[k]).__name__})" for k in hints if k in d and not _ok(d[k], hints[k])]
    missing = [f.name for f in dataclasses.fields(cls) if f.name in hints and f.default is dataclasses.MISSING and f.name not in d]
    if bad or missing:
        raise ConfigError(f"{where}: " + "; ".join(([f"wrong type: {', '.join(bad)}"] if bad else []) +
                                                   ([f"missing: {', '.join(missing)}"] if missing else [])))


class _Block:
    NESTED = {}   # key: the _Block class its value is checked as

    @classmethod
    def from_dict(cls, d, where=None):
        where = where or cls.__name__
        _check(cls, d, where)
        for k, sub in cls.NESTED.items():
            if isinstance(d.get(k), dict):
                sub.from_dict(d[k], f"{where} {k}")
        names = {f.name for f in dataclasses.fields(cls)} - {"extra", "keys"}
        return cls(**{k: v for k, v in d.items() if k in names}, extra={k: v for k, v in d.items() if k not in names},
                   keys=tuple(d))

    def to_dict(self):
        """The mapping from_dict read, in its order."""
        return {k: self.extra[k] if k in self.extra else getattr(self, k) for k in self.keys}


_UNSET = type("Unset", (), {"__repr__": lambda s: "UNSET"})()   # absent from cfg.json (None is a value: "gguf": null)
S, B, I, L = Optional[str], Optional[bool], Optional[int], Optional[list]


def _opt():
    return dataclasses.field(default=_UNSET)


@dataclasses.dataclass(frozen=True)
class ChatBlock(_Block):
    """How the model's chat template renders (chat_probe.py derives it; templates/control.loom IF_CHAT blocks read it)."""
    format: S = _opt()
    bos: S = _opt()
    system_prefix: S = _opt()
    system_suffix: S = _opt()
    user_prefix: S = _opt()
    assistant_prefix: S = _opt()
    assistant_suffix: S = _opt()
    generation_prompt: S = _opt()
    suffix: S = _opt()
    terminal: S = _opt()
    default_system: S = _opt()
    think_open: S = _opt()
    think_close: S = _opt()
    thinking: S = _opt()
    thinking_default: B = _opt()
    starts_in_reasoning: B = _opt()
    call_format: S = _opt()
    tools_format: S = _opt()
    tools_indent: I = _opt()
    nonspecial_tokens: L = _opt()
    reasoning_instructions: Optional[dict] = _opt()
    extra: dict = dataclasses.field(default_factory=dict)
    keys: tuple = ()


@dataclasses.dataclass(frozen=True)
class ModelConfig(_Block):
    """cfg.json. The required fields are the decoder geometry every kit reads; the rest are typed when present."""
    name: str
    arch: str
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    ffn: Union[int, list] = _opt()
    gguf: S = _opt()
    context_length: I = _opt()
    rms_eps: Optional[float] = _opt()
    rope_theta: Optional[float] = _opt()
    rope_type: S = _opt()
    rope_dims: I = _opt()
    qk_norm: B = _opt()
    attn_gate: Union[bool, str, None] = _opt()
    post_norms: B = _opt()
    embed_norm: B = _opt()
    embed_scale: Optional[float] = _opt()
    sliding_window: I = _opt()
    sliding_layers: L = _opt()
    nope_layers: L = _opt()
    global_layers: L = _opt()
    recurrent_layers: L = _opt()
    shortconv_layers: L = _opt()
    kv_layers: I = _opt()
    kv_shared_from: I = _opt()
    tied_embeddings: B = _opt()
    bos_id: I = _opt()
    eos_id: I = _opt()
    extra_eos_ids: L = _opt()
    attn_sinks: B = _opt()
    model_id: S = _opt()
    chat: Optional[dict] = _opt()
    moe: Optional[dict] = _opt()
    gdn: Optional[dict] = _opt()
    vision: Optional[dict] = _opt()
    draft: Optional[dict] = _opt()
    drafter: Optional[dict] = _opt()
    mtp: Optional[dict] = _opt()
    extra: dict = dataclasses.field(default_factory=dict)
    keys: tuple = ()
    NESTED = {"chat": ChatBlock}

    @property
    def chat_block(self):
        return ChatBlock.from_dict(self.chat) if isinstance(self.chat, dict) else None


def check(cfg, where="cfg.json"):
    return ModelConfig.from_dict(cfg, where)
