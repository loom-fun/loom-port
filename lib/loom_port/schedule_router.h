// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_SCHEDULE_ROUTER_H_
#define LOOM_PORT_LIB_LOOM_PORT_SCHEDULE_ROUTER_H_

#include <cstdint>
#include <string_view>
#include <vector>

namespace hrx::model {
struct ModelDescriptor;
}

namespace hrx::loom_port {

struct PlatformProfile;

struct ScheduleFacts {
  const PlatformProfile &platform;
  uint64_t prefill_capacity = 0;
};

// These bindings apply to the architecture product before native linking.
// Returned keys are string literals owned by the rule table.
std::vector<const char *> SelectEarlyScheduleBindings(ScheduleFacts facts);

struct SchedulePlan {
  std::vector<const char *> products;
  std::vector<const char *> early_bindings;
};

// Some platform products supply operations used by particular model families.
std::vector<const char *>
SelectArchitectureProducts(std::string_view family,
                           const PlatformProfile &platform);

SchedulePlan PlanSchedules(const model::ModelDescriptor &model,
                           ScheduleFacts facts, uint64_t context_capacity,
                           bool selective_platform_products);

} // namespace hrx::loom_port

#endif // LOOM_PORT_LIB_LOOM_PORT_SCHEDULE_ROUTER_H_
