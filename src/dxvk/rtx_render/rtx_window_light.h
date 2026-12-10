// SPDX-License-Identifier: MIT
// Local runtime window lighting. See CREDITS.md.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "rtx/pass/window_light_args.h"

namespace dxvk {
class WindowLightRules {
public:
  static std::vector<std::string> parseNameRules(const std::string& text) {
    std::vector<std::string> entries;
    size_t begin = 0;
    while (begin < text.size()) {
      const size_t end = text.find_first_of(";\r\n", begin);
      const auto entry = text.substr(begin, end == std::string::npos ? end : end - begin);
      const size_t first = entry.find_first_not_of(" \t");
      if (first != std::string::npos) {
        entries.push_back(entry.substr(first, entry.find_last_not_of(" \t") - first + 1));
      }
      if (end == std::string::npos) {
        break;
      }
      begin = end + 1;
    }
    return entries;
  }

  static std::string nameRuleKey(std::string entry) {
    return lower(std::move(entry));
  }

  static std::string serializeNameRules(const std::vector<std::string>& entries) {
    std::string serialized;
    std::unordered_set<std::string> seen;
    for (const auto& entry : entries) {
      if (entry.empty() || !seen.insert(nameRuleKey(entry)).second) {
        continue;
      }
      if (!serialized.empty()) {
        serialized += ';';
      }
      serialized += entry;
    }
    // The config reader treats a blank value as absent. A separator by itself keeps the list empty on reload.
    if (serialized.empty()) {
      serialized = ";";
    }
    return serialized;
  }

  // Removes any case-insensitive matches of `rulesToRemove` from `existingText`.
  // Returns true and writes the re-serialized list to `outSerialized` only if at least one rule was removed.
  static bool removeNameRules(const std::string& existingText,
                              const std::vector<std::string>& rulesToRemove,
                              std::string& outSerialized) {
    if (rulesToRemove.empty()) {
      return false;
    }
    std::unordered_set<std::string> removeKeys;
    for (const auto& rule : rulesToRemove) {
      std::string key = nameRuleKey(rule);
      if (!key.empty()) {
        removeKeys.insert(std::move(key));
      }
    }
    if (removeKeys.empty()) {
      return false;
    }

    auto entries = parseNameRules(existingText);
    const size_t before = entries.size();
    entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const std::string& entry) {
      return removeKeys.find(nameRuleKey(entry)) != removeKeys.end();
    }), entries.end());
    if (entries.size() == before) {
      return false;
    }

    outSerialized = serializeNameRules(entries);
    return true;
  }

  bool configure(const std::string& textureNames) {
    if (m_text == textureNames) {
      return false;
    }
    m_text = textureNames;
    m_textureRules.clear();
    split(textureNames, m_textureRules);
    return true;
  }

  bool matchesTextureName(std::string_view name) const {
    return matches(m_textureRules, name);
  }

  bool matchesTextureName(const char* name) const {
    return name != nullptr && matchesTextureName(std::string_view(name));
  }

  size_t textureRuleCount() const { return m_textureRules.size(); }

private:
  static void split(const std::string& text, std::vector<std::string>& out) {
    size_t begin = 0;
    while (begin < text.size()) {
      const size_t end = text.find_first_of(";\r\n", begin);
      std::string token = lower(text.substr(begin, end == std::string::npos ? end : end - begin));
      const size_t first = token.find_first_not_of(" \t");
      if (first != std::string::npos) {
        out.push_back(token.substr(first, token.find_last_not_of(" \t") - first + 1));
      }
      if (end == std::string::npos) { break; }
      begin = end + 1;
    }
  }

  static bool matches(const std::vector<std::string>& rules, std::string_view name) {
    if (rules.empty() || name.empty()) { return false; }
    for (const auto& rule : rules) {
      if (rule.empty() || rule.size() > name.size()) { continue; }
      for (size_t i = 0; i + rule.size() <= name.size(); ++i) {
        size_t j = 0;
        for (; j < rule.size(); ++j) {
          char c = name[i + j];
          if (c >= 'A' && c <= 'Z') { c = char(c + ('a' - 'A')); }
          if (c != rule[j]) { break; }
        }
        if (j == rule.size()) { return true; }
      }
    }
    return false;
  }

  static std::string lower(std::string text) {
    for (char& c : text) {
      if (c >= 'A' && c <= 'Z') { c = char(c + ('a' - 'A')); }
    }
    return text;
  }

  std::string m_text;
  std::vector<std::string> m_textureRules;
};

  // Values are stored in the two-bit window class field of the GPU surface.
  enum class WindowLightClass : uint8_t {
    None = 0,
    Islands = 1,
    StreetLamp = 2,
    UvGrid = 3,
  };

  class WindowLightTextureRules {
  public:
    bool configure(const std::string& windows, const std::string& lamps,
                   const std::string& uvGrid, bool streetLampsEnabled) {
      const bool windowsChanged = m_windows.configure(windows);
      const bool lampsChanged = m_lamps.configure(lamps);
      const bool gridChanged = m_uvGrid.configure(uvGrid);
      const bool lampToggleChanged = m_streetLampsEnabled != streetLampsEnabled;
      m_streetLampsEnabled = streetLampsEnabled;
      return windowsChanged || lampsChanged || gridChanged || lampToggleChanged;
    }

    WindowLightClass classify(std::string_view name) const {
      if (m_streetLampsEnabled && m_lamps.matchesTextureName(name)) {
        return WindowLightClass::StreetLamp;
      }
      if (m_uvGrid.matchesTextureName(name)) {
        return WindowLightClass::UvGrid;
      }
      return m_windows.matchesTextureName(name) ? WindowLightClass::Islands : WindowLightClass::None;
    }

    static WindowLightClass combine(WindowLightClass original, WindowLightClass replacement) {
      if (original == WindowLightClass::StreetLamp || replacement == WindowLightClass::StreetLamp) {
        return WindowLightClass::StreetLamp;
      }
      return std::max(original, replacement);
    }

  private:
    WindowLightRules m_windows, m_lamps, m_uvGrid;
    bool m_streetLampsEnabled = false;
  };

  struct WindowLightGameInputs {
    std::optional<float> hour;
    std::optional<uint32_t> day;
    std::optional<bool> badWeather;
  };

  class WindowLightClock {
  public:
    void update(WindowLightArgs& args, const WindowLightGameInputs& input,
                float ratio, float startHour, float endHour, uint32_t manualSeed, bool synchronizeWindows = false) {
      if (input.hour.has_value() && std::isfinite(*input.hour)) {
        m_hour = wrapHour(*input.hour);
      }
      if (input.day.has_value()) {
        m_day = input.day;
      }
      if (input.badWeather.has_value()) {
        m_badWeather = *input.badWeather;
      }
      const float start = wrapHour(startHour);
      const float end = wrapHour(endHour);
      const float length = wrapHour(end - start);
      args.litRatio = std::isfinite(ratio) ? std::clamp(ratio, 0.0f, 1.0f) : 0.0f;
      bool night = true;
      uint32_t nightDay = m_day.value_or(0);
      if (m_hour.has_value() && length > 0.0f) {
        const float elapsed = wrapHour(*m_hour - start);
        night = elapsed < length;
        args.litRatio *= night ? 1.0f - elapsed / length : 0.0f;
        // The night beginning before midnight belongs to the preceding calendar day.
        if (end < start && *m_hour < start) {
          --nightDay;
        }
      }

      const bool wrappedNight = m_hour.has_value() && night && end < start;
      const bool afterMidnight = wrappedNight && *m_hour < end;
      if (wrappedNight && m_day.has_value()) {
        const bool newNight = !m_wasWrappedNight || (m_wasAfterMidnight && !afterMidnight);
        // Keep the night ordinal while separate clock and date updates catch up.
        if (newNight || !m_nightOrdinal.has_value()) {
          if (m_nightOrdinal.has_value()) {
            const uint32_t forwardDays = nightDay - *m_nightOrdinal;
            if (!forwardDays || forwardDays >= 0x80000000u) {
              // A scripted clock may start the next evening without advancing the date.
              nightDay = *m_nightOrdinal + 1u;
            }
          }
          m_nightOrdinal = nightDay;
        }
        nightDay = *m_nightOrdinal;
      }
      m_wasWrappedNight = wrappedNight;
      m_wasAfterMidnight = afterMidnight;

      args.streetLampOn = night;
      if (synchronizeWindows) {
        args.litRatio = night ? 1.0f : 0.0f;
      }
      args.nightSeed = manualSeed ^ (m_day.has_value() ? daySeed(nightDay) : 0u);
    }

  private:
    static float wrapHour(float hour) {
      if (!std::isfinite(hour)) {
        return 0.0f;
      }
      const float wrapped = std::fmod(hour, 24.0f);
      return wrapped < 0.0f ? wrapped + 24.0f : wrapped;
    }
    static uint32_t daySeed(uint32_t day) {
      uint32_t hash = day * 0x9E3779B1u;
      hash = (hash ^ (hash >> 16)) * 0x7FEB352Du;
      hash = (hash ^ (hash >> 15)) * 0x846CA68Bu;
      return hash ^ (hash >> 16);
    }
    std::optional<float> m_hour;
    std::optional<uint32_t> m_day;
    std::optional<uint32_t> m_nightOrdinal;
    bool m_badWeather = false;
    bool m_wasWrappedNight = false;
    bool m_wasAfterMidnight = false;
  };

  class WindowLightState {
  public:
    RTX_OPTION("rtx.windowLight", bool, syncWithStreetLamps, false, "Switch matching windows together using the configured night hours.");

    void fillShaderParams(WindowLightArgs& args);

  private:
    WindowLightClock m_clock;
  };
}
