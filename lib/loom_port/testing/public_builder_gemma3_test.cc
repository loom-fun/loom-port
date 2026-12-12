// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom_port/testing/public_builder_test_support.h"
#include "gtest/gtest.h"

namespace hrx::loom_port {
namespace {

TEST(PublicGgufBuilderGemma3, RealModuleOwnsItsLifetime) {
  testing::RunRealModuleLifecycle("LOOM_PORT_TEST_GEMMA_GGUF", "gemma3",
                                  "gemma3");
}

} // namespace
} // namespace hrx::loom_port
