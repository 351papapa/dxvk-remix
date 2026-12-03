// SPDX-License-Identifier: MIT
// Local runtime feature source. See CREDITS.md.
#pragma once
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace dxvk {
  class OriginalTextureNames {
  public:
    void refresh(const std::filesystem::path& folder);
    void requestReload() { m_reload = true; }
    size_t skippedFiles() const { return m_skipped; }
    size_t loadedFiles() const { return m_files; }
    bool loading() const { return m_pendingLoad.valid(); }
    const std::string* originalTextureName(uint64_t hash) const;
    size_t mappedTextures() const { return m_textureNames.size(); }
    size_t ambiguousTextures() const { return m_ambiguousTextures; }

  private:
    static std::string lower(std::string text);
    void load(const std::filesystem::path& folder);
    std::unordered_map<uint64_t, std::unordered_set<std::string>> m_textureNames;
    size_t m_ambiguousTextures = 0;
    size_t m_skipped = 0, m_files = 0;
    bool m_loaded = false, m_reload = false;
    std::future<std::unique_ptr<OriginalTextureNames>> m_pendingLoad;
  };
}
