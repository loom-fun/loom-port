// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_ROTARY_FREQUENCIES_H_
#define LOOM_PORT_LIB_LOOM_PORT_ROTARY_FREQUENCIES_H_
#include <cstdint>
#include <string>
#include <vector>
namespace hrx::loom_port {
// Exact ordinary NeoX recipe. Unsupported inputs retain device computation.
bool OrdinaryRotaryFrequencyBits(uint64_t width, float log_step,
                                 std::vector<uint32_t> *bits);
std::string EmitOrdinaryRotaryFrequencies(uint64_t width, float log_step,
                                          uint64_t stationary_pairs = 0);
} // namespace hrx::loom_port
#endif
