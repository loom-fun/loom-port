// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_PORT_PUBLICATION_INTERNAL_H_
#define LOOM_PORT_LIB_LOOM_PORT_PUBLICATION_INTERNAL_H_
#include "lib/loom_port/publication.h"
#include "tools/model/text_metadata.h"
#include <cstdio>
#include <optional>
#include <string_view>
namespace hrx::loom_port::internal {
PublicationLayout SpecPublicationLayout(std::string_view family);

const model::DeclaredToken *DeclaredRole(const model::TextMetadata &,
                                         std::string_view);
bool ReadTokenIdentity(const model::TextMetadata &,
                       const model::DeclaredToken &, TokenIdentity *,
                       std::string *);
bool DeriveSourcePublication(FILE *, PublicationLayout,
                             std::string_view config_prefix,
                             const model::TextMetadata &,
                             std::optional<PublicationTokenFacts> *,
                             std::string *);
} // namespace hrx::loom_port::internal
#endif
