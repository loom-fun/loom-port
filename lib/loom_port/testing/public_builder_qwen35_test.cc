// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/public_builder_test_support.h"
#include "gtest/gtest.h"

namespace hrx::loom_port {
namespace {

TEST(PublicGgufBuilderQwen35, RealModuleOwnsItsLifetime) {
  testing::RunRealModuleLifecycle("LOOM_PORT_TEST_QWEN_GGUF", "qwen35",
                                  "qwen35");
}

} // namespace
} // namespace hrx::loom_port
