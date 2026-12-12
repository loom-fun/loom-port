#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
set -euo pipefail

usage() {
  echo "Usage: $0 [--gguf PATH] [--tokenizer PATH] [--llama-server PATH] [--platform SELECTOR]"
  echo "Uses TINYSTORIES_GGUF, TINYSTORIES_TOKENIZER and TINYSTORIES_LLAMA_SERVER as defaults."
  echo "The platform defaults to auto. Set LOOM_GPU_LEASE_SCRIPT to use a lease wrapper."
  echo "Set TINYSTORIES_MEMORY_MAX_BYTES or TINYSTORIES_MEMORY_SWAP_MAX_BYTES to check cgroup limits."
}

gguf=${TINYSTORIES_GGUF:-}
tokenizer=${TINYSTORIES_TOKENIZER:-}
llama_server=${TINYSTORIES_LLAMA_SERVER:-}
platform=${TINYSTORIES_PLATFORM:-auto}
while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --gguf|--tokenizer|--llama-server|--platform)
      if (($# < 2)) || [[ $2 == --* ]]; then
        usage >&2
        exit 2
      fi
      case "$1" in
        --gguf) gguf=$2 ;;
        --tokenizer) tokenizer=$2 ;;
        --llama-server) llama_server=$2 ;;
        --platform) platform=$2 ;;
      esac
      shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done

lease=${LOOM_GPU_LEASE_SCRIPT:-${GPU_LEASE_RUN_UNDER:-}}
llama_server=${llama_server:-$(command -v llama-server || true)}
if [[ -z $gguf || ! -f $gguf ]]; then
  echo "Supply a local Stories15M GGUF with --gguf or TINYSTORIES_GGUF." >&2
  exit 2
fi
if [[ -z $tokenizer ]]; then
  tokenizer=$(dirname -- "$gguf")/tokenizer.json
fi
if [[ ! -f $tokenizer || ! -x $llama_server ]]; then
  echo "A local Stories15M tokenizer and executable llama-server are required." >&2
  exit 2
fi

# Preserve the GGUF suffix when the input is a cache alias to a blob.
gguf=$(cd -- "$(dirname -- "$gguf")" && pwd -P)/$(basename -- "$gguf")
export TINYSTORIES_GGUF=$gguf
export TINYSTORIES_TOKENIZER=$(realpath -- "$tokenizer")
export TINYSTORIES_LLAMA_SERVER=$(realpath -- "$llama_server")
export TINYSTORIES_PLATFORM=$platform

lease_args=()
if [[ -n $lease ]]; then
  if [[ ! -x $lease ]]; then
    echo "Cannot execute the configured GPU lease wrapper: $lease" >&2
    exit 2
  fi
  lease_args=(
    "--run_under=$(realpath -- "$lease")"
    --test_env=XDG_RUNTIME_DIR --test_env=DBUS_SESSION_BUS_ADDRESS
    --test_env=LOOMIFY_GPU_LEASE_LOCK --test_env=LOOMIFY_GPU_LEASE_EXCLUSIVE
    --test_env=LOOMIFY_GPU_MEMORY_MAX --test_env=LOOMIFY_GPU_LEASE_TRACE
  )
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${BAZEL:-bazel}" test //tools/loom-port/testing:tinystories_amd_gpu_hardware_test \
  --compilation_mode=opt --check_visibility=false --test_strategy=standalone \
  "${lease_args[@]}" --test_timeout=1860,2100,2700,5400 \
  --nocache_test_results --test_output=all \
  --test_env=TINYSTORIES_GGUF --test_env=TINYSTORIES_TOKENIZER \
  --test_env=TINYSTORIES_LLAMA_SERVER --test_env=TINYSTORIES_PLATFORM \
  --test_env=TINYSTORIES_MEMORY_MAX_BYTES --test_env=TINYSTORIES_MEMORY_SWAP_MAX_BYTES
