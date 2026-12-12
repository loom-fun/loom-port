// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/asset_bundle.h"

#include <filesystem>
#include <fstream>
#include <unordered_map>
#include "zstd.h"

namespace hrx::loom {
namespace {
using namespace asset_format;
bool Fail(std::string *error, const std::string &message) {
  if (error)
    *error = message;
  return false;
}
} // namespace

struct AssetBundle::Impl {
  struct Entry {
    uint64_t offset;
    uint32_t packed;
    uint32_t raw;
    Format format;
  };
  std::string storage;
  std::string_view frames;
  std::unordered_map<std::string_view, Entry> entries;
  std::unique_ptr<ZSTD_DDict, decltype(&ZSTD_freeDDict)> dictionary{
      nullptr, ZSTD_freeDDict};
};

AssetBundle::AssetBundle() : impl_(std::make_unique<Impl>()) {}
AssetBundle::~AssetBundle() = default;

std::shared_ptr<const AssetBundle> AssetBundle::Open(const std::string &path,
                                                     std::string *error) {
  const auto invalid = [&](const char *why) {
    Fail(error, "invalid Loom asset bundle '" + path + "': " + why);
    return std::shared_ptr<const AssetBundle>();
  };
  std::error_code status;
  if (!std::filesystem::is_regular_file(path, status))
    return invalid("expected a regular file");
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  if (!input || size < 0 || size > kMaxArchiveSize)
    return invalid("cannot read bundle or size exceeds limit");
  auto bundle = std::shared_ptr<AssetBundle>(new AssetBundle);
  auto &impl = *bundle->impl_;
  impl.storage.resize(static_cast<size_t>(size));
  input.seekg(0);
  if (!input.read(impl.storage.data(), size))
    return invalid("incomplete read");
  std::string_view bytes = impl.storage;
  if (bytes.size() < kHeaderSize || bytes.substr(0, kMagic.size()) != kMagic)
    return invalid("unrecognized header");
  bytes.remove_prefix(kMagic.size());
  const auto count = Take(bytes, 4);
  const auto index_size = Take(bytes, 4);
  const auto dict_size = Take(bytes, 4);
  if (!count || count > kMaxEntries || index_size < count * kEntrySize ||
      index_size > bytes.size() || !dict_size ||
      dict_size > kMaxDictionarySize || dict_size > bytes.size() - index_size)
    return invalid("invalid index or dictionary bounds");
  auto index = bytes.substr(0, index_size);
  const auto dict = bytes.substr(index_size, dict_size);
  if (ZSTD_getDictID_fromDict(dict.data(), dict.size()) == 0)
    return invalid("unrecognized dictionary");
  impl.dictionary.reset(ZSTD_createDDict(dict.data(), dict.size()));
  if (!impl.dictionary)
    return invalid("cannot prepare compression dictionary");
  impl.frames = bytes.substr(index_size + dict_size);
  impl.entries.reserve(count);
  std::string_view previous;
  for (uint64_t i = 0; i < count; ++i) {
    if (index.size() < kEntrySize)
      return invalid("truncated index record");
    const auto name_size = Take(index, 2);
    const auto format = static_cast<Format>(Take(index, 1));
    const auto reserved = Take(index, 1);
    const auto offset = Take(index, 8);
    const auto packed = static_cast<uint32_t>(Take(index, 4));
    const auto raw = static_cast<uint32_t>(Take(index, 4));
    if (name_size > index.size() || reserved ||
        (format != Format::kText && format != Format::kBytecode) || !raw ||
        raw > kMaxAssetSize || !packed || offset > impl.frames.size() ||
        packed > impl.frames.size() - offset)
      return invalid("invalid index record");
    const auto name = index.substr(0, name_size);
    index.remove_prefix(name_size);
    if (!ValidName(name) || name <= previous)
      return invalid("invalid or unordered asset name");
    impl.entries.emplace(name, Impl::Entry{offset, packed, raw, format});
    previous = name;
  }
  if (!index.empty())
    return invalid("trailing index bytes");
  return bundle;
}

bool AssetBundle::Contains(std::string_view name) const {
  return impl_->entries.find(name) != impl_->entries.end();
}

bool AssetBundle::Read(std::string_view name, std::string *bytes,
                       Format *format, std::string *error) const {
  const auto fail = [&](const char *reason) {
    return Fail(error, "Loom asset '" + std::string(name) + "': " + reason);
  };
  const auto found = impl_->entries.find(name);
  if (found == impl_->entries.end())
    return fail("missing bundle entry");
  const auto &entry = found->second;
  const auto frame = impl_->frames.substr(entry.offset, entry.packed);
  if (ZSTD_getFrameContentSize(frame.data(), frame.size()) != entry.raw)
    return fail("unexpected frame content size");
  std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> context(
      ZSTD_createDCtx(), ZSTD_freeDCtx);
  if (!context)
    return fail("cannot allocate decompression context");
  std::string decoded(entry.raw, '\0');
  const auto size = ZSTD_decompress_usingDDict(
      context.get(), decoded.data(), decoded.size(), frame.data(), frame.size(),
      impl_->dictionary.get());
  if (ZSTD_isError(size))
    return fail(ZSTD_getErrorName(size));
  if (size != entry.raw)
    return fail("incorrect decompressed size");
  *format = entry.format;
  *bytes = std::move(decoded);
  return true;
}
} // namespace hrx::loom
