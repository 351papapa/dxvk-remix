// SPDX-License-Identifier: MIT
#pragma once

#include "rtx_window_topology.h"
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace dxvk::window_authored {
  inline constexpr uint32_t maxWindowGroupRecords = 2048;
  inline constexpr uint32_t maxWindowGroupPrimitives = 2'000'000;
  inline constexpr size_t maxWindowGroupFileBytes = 16 * 1024 * 1024;

  inline uint64_t fingerprint(const WindowTopologyInput& input) {
    const bool indexed = input.indexWidth != 0;
    if (input.topology != WindowPrimitiveTopology::TriangleList || !input.triangleCount ||
        input.triangleCount > maxWindowGroupPrimitives || input.positions.empty() || input.texcoords.empty() ||
        input.positionStride < 12 || input.texcoordStride < 8 ||
        (indexed && (input.indexCount != uint64_t(input.triangleCount) * 3 ||
          (input.indexWidth != 2 && input.indexWidth != 4) || input.indexStride < input.indexWidth ||
          input.indices.empty() || input.indices.size() < uint64_t(input.indexCount - 1) * input.indexStride + input.indexWidth)) ||
        (!indexed && input.vertexCount != uint64_t(input.triangleCount) * 3)) {
      return 0;
    }
    uint64_t hash = 14695981039346656037ull;
    const auto append = [&hash](uint32_t word) {
      for (uint32_t shift = 0; shift < 32; shift += 8)
        hash = (hash ^ ((word >> shift) & 255u)) * 1099511628211ull;
    };
    append(input.triangleCount);
    for (uint32_t triangle = 0; triangle < input.triangleCount; ++triangle) {
      std::array<std::array<int32_t, 5>, 3> corners {};
      for (uint32_t corner = 0; corner < 3; ++corner) {
        const uint32_t element = triangle * 3 + corner;
        uint32_t vertex = element;
        if (indexed) {
          const auto* ptr = input.indices.data() + size_t(element) * input.indexStride;
          vertex = 0;
          for (uint32_t i = 0; i < input.indexWidth; ++i)
            vertex |= uint32_t(ptr[i]) << (8 * i);
        }
        const auto position = uint64_t(vertex) * input.positionStride;
        const auto texcoord = uint64_t(vertex) * input.texcoordStride;
        if (vertex >= input.vertexCount || position + 12 > input.positions.size() || texcoord + 8 > input.texcoords.size())
          return 0;
        std::array<float, 5> values;
        std::memcpy(values.data(), input.positions.data() + position, 12);
        std::memcpy(values.data() + 3, input.texcoords.data() + texcoord, 8);
        for (size_t axis = 0; axis < values.size(); ++axis) {
          const double value = std::floor(double(values[axis]) * 4096 + .5);
          if (!std::isfinite(value) || value < std::numeric_limits<int32_t>::min() ||
              value > std::numeric_limits<int32_t>::max())
            return 0;
          corners[corner][axis] = static_cast<int32_t>(value);
        }
      }
      std::sort(corners.begin(), corners.end());
      for (const auto& corner : corners)
        for (const auto word : corner)
          append(uint32_t(word));
    }
    return hash;
  }

  struct Applied {
    const char* asset = nullptr;
    size_t groups = 0;
  };

  class GroupTable {
  public:
    static GroupTable load(const std::filesystem::path& path, std::string& error) {
      error.clear();
      std::ifstream file(path, std::ios::binary | std::ios::ate);
      if (!file) {
        std::error_code status;
        const bool exists = std::filesystem::exists(path, status);
        if (status || exists)
          error = "file cannot be opened";
        return {};
      }
      const std::streamoff size = file.tellg();
      if (size < 20 || size > std::streamoff(maxWindowGroupFileBytes)) {
        error = "file size outside supported range";
        return {};
      }
      std::vector<uint8_t> bytes(static_cast<size_t>(size));
      if (!file.seekg(0) || !file.read(reinterpret_cast<char*>(bytes.data()), size)) {
        error = "cannot read file";
        return {};
      }
      const size_t end = bytes.size() - 8;
      if (std::memcmp(bytes.data(), "VCWGRP01", 8) != 0) {
        error = "unexpected file version";
        return {};
      }
      uint64_t checksum = 14695981039346656037ull;
      uint64_t stored = 0;
      for (size_t i = 0; i < end; ++i)
        checksum = (checksum ^ bytes[i]) * 1099511628211ull;
      for (size_t i = 0; i < 8; ++i)
        stored |= uint64_t(bytes[end + i]) << (8 * i);
      if (checksum != stored) {
        error = "file checksum mismatch";
        return {};
      }

      Reader reader { bytes, end, 8 };
      uint32_t count = 0;
      if (!reader.read(count) || !count || count > maxWindowGroupRecords ||
          count > (end - reader.offset) / 36) {
        error = "invalid record count";
        return {};
      }
      GroupTable table;
      std::unordered_set<uint64_t> fingerprints;
      for (uint32_t index = 0; index < count; ++index) {
        uint64_t key = 0;
        uint32_t primitives = 0, entries = 0;
        uint16_t labelSize = 0, reserved = 0;
        if (!reader.read(key) || !reader.read(primitives) || !reader.read(entries) ||
            !reader.read(labelSize) || !reader.read(reserved) ||
            !key || !fingerprints.insert(key).second || primitives > maxWindowGroupPrimitives ||
            entries < 2 || entries > primitives || !labelSize || labelSize > 64 || reserved ||
            end - reader.offset < uint64_t(labelSize) + 8 * uint64_t(entries)) {
          error = "invalid or duplicate layout record";
          return {};
        }
        Record record;
        record.label.assign(reinterpret_cast<const char*>(bytes.data() + reader.offset), labelSize);
        reader.offset += labelSize;
        for (const char c : record.label) {
          if (!((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                c == '-' || c == '_' || c == '.')) {
            error = "invalid record label";
            return {};
          }
        }
        record.pairs.reserve(entries);
        std::unordered_map<uint32_t, size_t> rootCounts;
        for (uint32_t entry = 0; entry < entries; ++entry) {
          uint32_t triangle = 0, root = 0;
          if (!reader.read(triangle) || !reader.read(root) || triangle >= primitives || root > triangle ||
              (entry && triangle <= record.pairs.back().first) ||
              (root != triangle && rootCounts.find(root) == rootCounts.end())) {
            error = "unsorted, duplicate or invalid triangle/root pair";
            return {};
          }
          ++rootCounts[root];
          record.pairs.emplace_back(triangle, root);
        }
        for (const auto& [_, members] : rootCounts) {
          if (members < 2) {
            error = "window group has fewer than two triangles";
            return {};
          }
        }
        record.groups = rootCounts.size();
        table.records[primitives].emplace(key, std::move(record));
      }
      if (reader.offset != end) {
        error = "unexpected trailing data";
        return {};
      }
      table.recordCount = count;
      return table;
    }

    size_t size() const { return recordCount; }

    Applied apply(const WindowTopologyInput& input, std::vector<uint32_t>& ids) const {
      const auto cohort = records.find(input.triangleCount);
      if (ids.size() != input.triangleCount || cohort == records.end())
        return {};
      const auto match = cohort->second.find(fingerprint(input));
      if (match == cohort->second.end())
        return {};
      const Record& record = match->second;
      for (const auto& [triangle, root] : record.pairs)
        ids[triangle] = input.triangleCount + root;
      return { record.label.c_str(), record.groups };
    }

  private:
    struct Reader {
      const std::vector<uint8_t>& bytes;
      size_t end;
      size_t offset;
      template<class T>
      bool read(T& value) {
        if (end - offset < sizeof(T))
          return false;
        uint64_t result = 0;
        for (size_t i = 0; i < sizeof(T); ++i)
          result |= uint64_t(bytes[offset++]) << (8 * i);
        value = static_cast<T>(result);
        return true;
      }
    };

    struct Record {
      std::string label;
      size_t groups = 0;
      std::vector<std::pair<uint32_t, uint32_t>> pairs;
    };

    size_t recordCount = 0;
    std::unordered_map<uint32_t, std::unordered_map<uint64_t, Record>> records;
  };
}
