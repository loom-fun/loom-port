// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT
#include "lib/loom/asset_bundle.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include "gtest/gtest.h"

namespace hrx::loom {
namespace {
namespace fs = std::filesystem;
using asset_format::Format;

fs::path BundlePath() {
  return fs::path(std::getenv("TEST_SRCDIR")) /
         "_main/lib/serving/export.assets";
}

TEST(AssetBundle, ReadsTextAndBytecodeByLogicalName) {
  std::string error, bytes;
  const auto bundle = AssetBundle::Open(BundlePath().string(), &error);
  ASSERT_TRUE(bundle) << error;
  Format format;
  ASSERT_TRUE(bundle->Read("lib/serving/weights.loom", &bytes, &format, &error))
      << error;
  EXPECT_EQ(format, Format::kText);
  EXPECT_NE(bytes.find("@prepare_weight"), bytes.npos);
  ASSERT_TRUE(bundle->Read("lib/serving/control_interface.loom", &bytes,
                           &format, &error))
      << error;
  EXPECT_EQ(format, Format::kBytecode);
  EXPECT_FALSE(bundle->Contains("missing.loom"));
  EXPECT_FALSE(bundle->Read("missing.loom", &bytes, &format, &error));
  EXPECT_NE(error.find("missing.loom"), error.npos);
}

TEST(AssetBundle, RejectsNonRegularInput) {
  std::string error;
  EXPECT_FALSE(AssetBundle::Open(std::getenv("TEST_TMPDIR"), &error));
  EXPECT_NE(error.find("expected a regular file"), error.npos);
}

TEST(AssetBundle, RejectsMalformedIndexAndIsolatesCorruptFrame) {
  std::ifstream input(BundlePath(), std::ios::binary);
  ASSERT_TRUE(input);
  const std::string original((std::istreambuf_iterator<char>(input)), {});
  auto temporary = fs::path(std::getenv("TEST_TMPDIR")) / "altered.assets";
  std::string error;
  const auto write = [&](std::string_view content) {
    std::ofstream output(temporary, std::ios::binary);
    output.write(content.data(), content.size());
    output.close();
    ASSERT_TRUE(output);
  };
  write(std::string_view(original).substr(0, asset_format::kHeaderSize));
  EXPECT_FALSE(AssetBundle::Open(temporary.string(), &error));
  EXPECT_NE(error.find("bounds"), error.npos);

  std::string corrupt = original;
  auto header = std::string_view(original).substr(asset_format::kMagic.size());
  asset_format::Take(header, 4); // Entry count.
  const size_t index_size = asset_format::Take(header, 4);
  const size_t dict_size = asset_format::Take(header, 4);
  auto index =
      std::string_view(original).substr(asset_format::kHeaderSize, index_size);
  const auto name_size = asset_format::Take(index, 2);
  asset_format::Take(index, 2); // Format and reserved byte.
  const auto offset = asset_format::Take(index, 8);
  const auto packed = asset_format::Take(index, 4);
  asset_format::Take(index, 4); // Raw size.
  const auto damaged = index.substr(0, name_size);
  ASSERT_NE(damaged, "lib/serving/weights.loom");
  const auto checksum =
      asset_format::kHeaderSize + index_size + dict_size + offset + packed - 1;
  ASSERT_LT(checksum, corrupt.size());
  corrupt[checksum] ^= 1;
  write(corrupt);
  const auto bundle = AssetBundle::Open(temporary.string(), &error);
  ASSERT_TRUE(bundle) << error;
  std::string bytes;
  Format format;
  EXPECT_TRUE(bundle->Read("lib/serving/weights.loom", &bytes, &format, &error))
      << error;
  const auto saved = bytes;
  EXPECT_FALSE(bundle->Read(damaged, &bytes, &format, &error));
  EXPECT_EQ(bytes, saved);
  EXPECT_EQ(format, Format::kText);
  EXPECT_NE(error.find(damaged), error.npos);
}
} // namespace
} // namespace hrx::loom
