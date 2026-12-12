# Loom Port

Loom Port converts supported GGUF checkpoints into inspectable Loom modules,
bytecode, and model packages. The Linux wheel bundles the native `loom-port`
converter, the `loom-model-inspect` architecture inspector, and the converter's
required Loom resource closure.

```bash
python -m pip install loom-port
loom-port --help
loom-model-inspect --help
```

The wheel is a direct native-tool distribution. It does not provide legacy
Hugging Face shorthand or compatibility aliases, and it does not include model
weights. Use `loom-port --help` for GGUF, tokenizer, platform, and output options.

Loom Port is licensed under the MIT License. Copyright 2026 AMD ROCm™ Software.
