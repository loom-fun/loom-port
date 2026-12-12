// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_TESTING_PUBLIC_BUILDER_TEST_SUPPORT_H_
#define LOOM_PORT_LIB_LOOM_PORT_TESTING_PUBLIC_BUILDER_TEST_SUPPORT_H_

#include "loomc/loomc.h"

namespace hrx::loom_port::testing {

bool Ok(loomc_status_t status);
bool CreateContext(loomc_context_t **context);
void RunRealModuleLifecycle(const char *asset_environment,
                            const char *expected_family,
                            const char *scratch_name);

} // namespace hrx::loom_port::testing

#endif // LOOM_PORT_LIB_LOOM_PORT_TESTING_PUBLIC_BUILDER_TEST_SUPPORT_H_
