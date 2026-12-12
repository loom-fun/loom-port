// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_QWEN4EXP_H_
#define LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_QWEN4EXP_H_
#include "lib/loom_port/configuration.h"
namespace hrx::loom_port {
inline constexpr uint64_t kQwen4ExpMaxPrefillCapacity = 2048;

// Derives numerical bindings and the native state layout for an admitted trunk.
// Requires semantic admission and explicit primary-header vocabulary
// resolution. Failure preserves output. No file I/O, native module or kernel
// invocation.
bool EmitQwen4ExpConfiguration(const model::ModelDescriptor &,
                               const std::string &,
                               const ConfigurationSettings &,
                               ConfigurationFacts *, std::string *);
} // namespace hrx::loom_port
#endif
