// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#ifndef LOOM_PORT_LIB_LOOM_PORT_DFLASH_ATTACHMENT_H_
#define LOOM_PORT_LIB_LOOM_PORT_DFLASH_ATTACHMENT_H_

#include "lib/loom_port/gguf_model_builder_internal.h"
#include "tools/model/dflash_descriptor.h"

namespace hrx::loom_port {

struct DFlashAttachment {
  GgufSourceMember source;
  GgufSourceMember target;
  std::string identity;
  model::DFlashDescriptor descriptor;
};

bool ReadDFlashAttachment(const std::string &draft_path,
                          const std::string &target_path,
                          const model::ModelDescriptor &target,
                          DFlashAttachment *attachment, std::string *error);
std::string DFlashParameterSource(std::string_view path);
std::string DFlashConfigurationSource(const model::DFlashDescriptor &draft);

} // namespace hrx::loom_port

#endif // LOOM_PORT_LIB_LOOM_PORT_DFLASH_ATTACHMENT_H_
