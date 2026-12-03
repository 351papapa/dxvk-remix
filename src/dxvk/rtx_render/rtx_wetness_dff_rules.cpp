// SPDX-License-Identifier: MIT
// Local runtime feature source. See CREDITS.md.
#include "rtx_wetness_dff_rules.h"
#include <charconv>
#include <chrono>
#include <fstream>
#include "../../../submodules/FidelityFX-SDK/Kits/OpenSource/nlohmann/json.hpp"

namespace dxvk {
  std::string OriginalTextureNames::lower(std::string text) {
    for (char& c : text) {
      if (c >= 'A' && c <= 'Z') {
        c = char(c + ('a' - 'A'));
      }
    }
    return text;
  }

  void OriginalTextureNames::load(const std::filesystem::path& folder) {
    m_textureNames.clear();
    m_ambiguousTextures = 0;
    m_files = m_skipped = 0;
    std::error_code error;
    auto it = std::filesystem::recursive_directory_iterator(folder,
      std::filesystem::directory_options::skip_permission_denied, error);
    const auto end = std::filesystem::recursive_directory_iterator();
    for (; !error && it != end; it.increment(error)) {
      if (it->path().extension() != ".json" || !it->is_regular_file(error)) {
        continue;
      }
      if (it->file_size(error) > 64 * 1024 * 1024 || error) {
        ++m_skipped;
        error.clear();
        continue;
      }
      try {
        std::ifstream file(it->path(), std::ios::binary);
        const auto doc = nlohmann::json::parse(file, nullptr, false);
        if (!doc.is_object() || doc.value("schema", 0) != 1 || !doc.contains("dff") ||
            !doc["dff"].is_string() || !doc.contains("meshes") || !doc["meshes"].is_array()) {
          ++m_skipped;
          continue;
        }
        if (doc["dff"].get_ref<const std::string&>().empty()) {
          ++m_skipped;
          continue;
        }
        auto collectDraws = [&](const nlohmann::json& draws, const std::string& textureName) {
          if (textureName.empty() || !draws.is_array()) { return; }
          const auto normalizedTexture = lower(textureName);
          for (const auto& draw : draws) {
            if (!draw.is_object() || !draw.contains("hashes") || !draw["hashes"].is_array()) { continue; }
            for (const auto& record : draw["hashes"]) {
              if (!record.is_object() || !record.contains("texture0_hash") || !record["texture0_hash"].is_string()) { continue; }
              auto text = record["texture0_hash"].get<std::string>();
              if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) { text.erase(0, 2); }
              uint64_t hash = 0;
              const auto parsed = std::from_chars(text.data(), text.data() + text.size(), hash, 16);
              if (parsed.ec == std::errc() && parsed.ptr == text.data() + text.size() && hash != 0) {
                m_textureNames[hash].insert(normalizedTexture);
              }
            }
          }
        };
        for (const auto& mesh : doc["meshes"]) {
          if (!mesh.is_object()) { continue; }
          if (mesh.contains("materials") && mesh["materials"].is_array()) {
            for (const auto& material : mesh["materials"]) {
              if (material.is_object() && material.contains("draw_calls")) {
                const auto name = material.contains("texture") && material["texture"].is_string() ? material["texture"].get<std::string>() : std::string();
                collectDraws(material["draw_calls"], name);
              }
            }
          }
        }
        ++m_files;
      } catch (const std::exception&) {
        ++m_skipped;
      }
    }
    for (const auto& entry : m_textureNames) { m_ambiguousTextures += entry.second.size() > 1; }
  }

  void OriginalTextureNames::refresh(const std::filesystem::path& folder) {
    if (m_pendingLoad.valid() && m_pendingLoad.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      auto loaded = m_pendingLoad.get();
      m_textureNames = std::move(loaded->m_textureNames);
      m_ambiguousTextures = loaded->m_ambiguousTextures;
      m_files = loaded->m_files;
      m_skipped = loaded->m_skipped;
      m_loaded = true;
    }
    if (!m_pendingLoad.valid() && (m_reload || !m_loaded)) {
      m_reload = false;
      // Capture files may be on a slow disk. Publish the index when the scan completes.
      m_pendingLoad = std::async(std::launch::async, [folder] {
        auto result = std::make_unique<OriginalTextureNames>();
        result->load(folder);
        return result;
      });
    }
  }

  const std::string* OriginalTextureNames::originalTextureName(uint64_t hash) const {
    const auto it = m_textureNames.find(hash);
    return it != m_textureNames.end() && it->second.size() == 1 ? &*it->second.begin() : nullptr;
  }
}
