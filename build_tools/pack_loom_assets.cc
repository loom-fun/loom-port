// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/asset_bundle_format.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "zdict.h"
#include "zstd.h"

namespace {
using namespace hrx::loom::asset_format;

struct Product {
  std::string name;
  std::string bytes;
  Format format;
};

std::string Read(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  if (!input || size <= 0 || size > kMaxAssetSize)
    throw std::runtime_error("invalid asset size: " + path);
  std::string bytes(static_cast<size_t>(size), '\0');
  input.seekg(0);
  if (!input.read(bytes.data(), size))
    throw std::runtime_error("cannot read " + path);
  return bytes;
}

std::string Train(const std::vector<Product> &products) {
  std::string samples;
  std::vector<size_t> sizes;
  std::unordered_map<std::string_view, bool> seen;
  for (const auto &product : products) {
    if (product.format != Format::kBytecode ||
        !seen.emplace(product.bytes, true).second)
      continue;
    // Sample windows across each distinct product instead of letting a few
    // large kernels dominate the shared dictionary.
    const size_t width = std::min<size_t>(4096, product.bytes.size());
    const size_t count =
        std::min<size_t>(16, std::max<size_t>(1, product.bytes.size() / width));
    for (size_t i = 0; i < count; ++i) {
      const size_t offset =
          count == 1 ? 0 : i * (product.bytes.size() - width) / (count - 1);
      samples.append(product.bytes, offset, width);
      sizes.push_back(width);
    }
  }
  std::string dictionary(112640, '\0');
  const auto bytes =
      ZDICT_trainFromBuffer(dictionary.data(), dictionary.size(),
                            samples.data(), sizes.data(), sizes.size());
  if (ZDICT_isError(bytes))
    throw std::runtime_error(ZDICT_getErrorName(bytes));
  dictionary.resize(bytes);
  return dictionary;
}

size_t Check(size_t result) {
  if (ZSTD_isError(result))
    throw std::runtime_error(ZSTD_getErrorName(result));
  return result;
}

void Pack(std::vector<Product> products, const char *output_path) {
  std::sort(products.begin(), products.end(),
            [](const auto &a, const auto &b) { return a.name < b.name; });
  const std::string dictionary = Train(products);
  std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> context(
      ZSTD_createCCtx(), ZSTD_freeCCtx);
  if (!context)
    throw std::runtime_error("cannot allocate compressor");
  Check(ZSTD_CCtx_setParameter(context.get(), ZSTD_c_compressionLevel, 12));
  Check(ZSTD_CCtx_setParameter(context.get(), ZSTD_c_checksumFlag, 1));
  Check(ZSTD_CCtx_loadDictionary(context.get(), dictionary.data(),
                                 dictionary.size()));
  std::string index;
  std::string frames;
  struct Frame {
    size_t offset;
    size_t size;
  };
  std::unordered_map<std::string_view, Frame> compressed;
  std::string_view previous;
  for (const auto &product : products) {
    const auto &name = product.name;
    if (!ValidName(name) || name <= previous ||
        name.size() > std::numeric_limits<uint16_t>::max())
      throw std::runtime_error("invalid or duplicate asset name: " + name);
    previous = name;
    auto [entry, inserted] =
        compressed.emplace(product.bytes, Frame{frames.size(), 0});
    if (inserted) {
      const size_t offset = frames.size();
      frames.resize(offset + ZSTD_compressBound(product.bytes.size()));
      entry->second.size = Check(ZSTD_compress2(
          context.get(), frames.data() + offset, frames.size() - offset,
          product.bytes.data(), product.bytes.size()));
      frames.resize(offset + entry->second.size);
    }
    Append(index, name.size(), 2);
    Append(index, static_cast<uint8_t>(product.format), 1);
    Append(index, 0, 1);
    Append(index, entry->second.offset, 8);
    Append(index, entry->second.size, 4);
    Append(index, product.bytes.size(), 4);
    index += name;
  }
  if (kHeaderSize + index.size() + dictionary.size() + frames.size() >
      kMaxArchiveSize)
    throw std::runtime_error("bundle exceeds size limit");
  std::string header(kMagic);
  Append(header, products.size(), 4);
  Append(header, index.size(), 4);
  Append(header, dictionary.size(), 4);
  std::ofstream output(output_path, std::ios::binary);
  output << header << index << dictionary << frames;
  output.close();
  if (!output)
    throw std::runtime_error("cannot write asset bundle");
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 4 || (argc - 2) % 2 || (argc - 2) / 2 > kMaxEntries) {
    std::fprintf(stderr, "usage: pack_loom_assets OUTPUT [NAME FILE]...\n");
    return 1;
  }
  try {
    std::vector<Product> products;
    for (int i = 2; i < argc; i += 2) {
      const std::string_view file(argv[i + 1]);
      const bool bytecode =
          file.size() >= 7 && file.substr(file.size() - 7) == ".loombc";
      products.push_back({argv[i], Read(argv[i + 1]),
                          bytecode ? Format::kBytecode : Format::kText});
    }
    Pack(std::move(products), argv[1]);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "pack_loom_assets: %s\n", error.what());
    return 1;
  }
}
