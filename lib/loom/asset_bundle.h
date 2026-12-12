// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#ifndef LOOM_PORT_LIB_LOOM_ASSET_BUNDLE_H_
#define LOOM_PORT_LIB_LOOM_ASSET_BUNDLE_H_

#include "lib/loom/asset_bundle_format.h"
#include <memory>

namespace hrx::loom {
// An immutable index and dictionary. Concurrent reads use independent
// decompressors, and a read only inflates the requested frame.
class AssetBundle final {
public:
  static std::shared_ptr<const AssetBundle> Open(const std::string &path,
                                                 std::string *error);
  ~AssetBundle();

  bool Contains(std::string_view name) const;
  bool Read(std::string_view name, std::string *bytes,
            asset_format::Format *format, std::string *error) const;

private:
  AssetBundle();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace hrx::loom
#endif // LOOM_PORT_LIB_LOOM_ASSET_BUNDLE_H_
