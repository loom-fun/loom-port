// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_FFN_BINDING_H_
#define LOOM_PORT_LIB_LOOM_PORT_ARCHITECTURES_FFN_BINDING_H_

#include <cstdint>
#include <initializer_list>
#include <vector>

namespace hrx::model {
struct LayerDescriptor;
}

namespace hrx::loom_port::internal {
struct Producer;

// Bind the three standard FFN projections and append their existing lookup row.
// The selected caller retains its down-format admission; only gate and up use
// the canonical projection geometry checks.
bool BindFfnProjections(Producer &producer, const model::LayerDescriptor &layer,
                        uint64_t hidden,
                        std::initializer_list<uint32_t> down_formats,
                        std::vector<std::vector<uint64_t>> &rows);

// Canonical admission for all three operands, with an optional family
// whitelist.
bool BindCanonicalFfnProjections(
    Producer &, const model::LayerDescriptor &, uint64_t hidden,
    std::vector<std::vector<uint64_t>> &rows,
    std::initializer_list<uint32_t> formats = {},
    const char *encoding_error = "unsupported FFN projection encoding");
} // namespace hrx::loom_port::internal

#endif
