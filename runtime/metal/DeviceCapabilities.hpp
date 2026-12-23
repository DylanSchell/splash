#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace splash {

// Apple9 (M3, M4) runs matrix operations on the FP32 pipe, Apple10 (M5) and Apple11 (M6) on a per-core
// neural accelerator.
enum class GpuClass : uint8_t { Apple9, Apple10, Apple11 };

struct DeviceCapabilities {
    std::string deviceName = "unknown";
    // MACOS_MIN_VERSION in the Makefile.
    static constexpr uint32_t kMinimumMacosMajor = 26;
    static constexpr uint32_t kMinimumMacosMinor = 4;
    uint32_t macosMajor = 0;
    uint32_t macosMinor = 0;
    uint32_t macosPatch = 0;
    // Highest supported MTLGPUFamilyAppleN.
    static constexpr uint32_t kMinimumAppleGpuFamily = 9;
    uint32_t appleGpuFamily = 0;
    // Zero where IORegistry reports none; kernel policy then plans for kAssumedGpuCores.
    uint32_t gpuCoreCount = 0;
    static constexpr uint32_t kAssumedGpuCores = 32;
    uint64_t physicalMemoryBytes = 0;
    uint64_t recommendedMaxWorkingSetBytes = 0;
    uint64_t maxBufferLengthBytes = 0;
    uint64_t maxThreadgroupMemoryBytes = 0;
    // Of one-dimensional threadgroups.
    uint64_t maxThreadgroupWidth = 0;
    bool hasUnifiedMemory = false;
    // Bytes a second, from classMemoryBytesPerSecond rather than a probe at start, which other GPU work would
    // skew and so change greedy output between starts. 0 without a core count.
    uint64_t memoryBytesPerSecond = 0;

    [[nodiscard]] constexpr GpuClass gpuClass() const noexcept {
        return appleGpuFamily >= 11   ? GpuClass::Apple11
               : appleGpuFamily == 10 ? GpuClass::Apple10
                                      : GpuClass::Apple9;
    }
    // Whether the GPU has matrix units, which multiply int8 faster than bf16: others do not.
    [[nodiscard]] constexpr bool hasMatrixUnits() const noexcept { return gpuClass() != GpuClass::Apple9; }
    // A class's memory rate: what five starts of its Mac read on a GPU held alone, at the nearest 1.05^n (the
    // higher of the M5 Max's two): a 10-core M4 109.6 GB/s, a 12-core M6 161.9, a 16- and a 20-core M5 Pro 290.7,
    // a 32-core M5 Max 450.9. A core count its family does not list reads at the rate a core of the count listed
    // nearest below it (the family's least, below them all) times its cores, but no faster than the count listed
    // nearest above it: a GPU's DRAM grows with its dies and their cores, and a part of fewer cores keeps its
    // die's (the 16-core M5 Pro reads the 20-core's rate). A 64-core M5 Ultra so reads 901.9 GB/s, twice the
    // 32-core M5 Max. A device that reports no core count has none (0).
    [[nodiscard]] static constexpr uint64_t classMemoryBytesPerSecond(GpuClass gpu, uint32_t gpuCores) noexcept {
        struct Class {
            GpuClass gpu;
            uint32_t cores;
            uint64_t bytesPerSecond;
        };
        // Sorted by family and count, rates never falling within a family: the lookup relies on it.
        constexpr Class kClasses[] = {{GpuClass::Apple9, 10, 109'553'136'383},  {GpuClass::Apple10, 16, 290'677'085'356},
                                      {GpuClass::Apple10, 20, 290'677'085'356}, {GpuClass::Apple10, 32, 450'935'564'252},
                                      {GpuClass::Apple11, 12, 161'859'877'733}};
        static_assert(
            [](const auto &classes) {
                const Class *previous = nullptr;
                for (const Class &entry : classes) {
                    if (previous && !(previous->gpu < entry.gpu ||
                                      (previous->gpu == entry.gpu && previous->cores < entry.cores &&
                                       previous->bytesPerSecond <= entry.bytesPerSecond)))
                        return false;
                    previous = &entry;
                }
                return true;
            }(kClasses),
            "memory rates are sorted by family and count, a family's rates never falling");
        const Class *below = nullptr, *above = nullptr;
        for (const Class &entry : kClasses)
            if (entry.gpu == gpu && entry.cores <= gpuCores) below = &entry;
            else if (entry.gpu == gpu && !above) above = &entry;
        const Class *scaled = below ? below : above;
        if (!gpuCores || !scaled) return 0;
        const auto rate = static_cast<uint64_t>(static_cast<unsigned __int128>(scaled->bytesPerSecond) * gpuCores /
                                                scaled->cores);
        return above && above->bytesPerSecond < rate ? above->bytesPerSecond : rate;
    }
    [[nodiscard]] constexpr uint32_t plannedGpuCores() const noexcept {
        return gpuCoreCount ? gpuCoreCount : kAssumedGpuCores;
    }

    [[nodiscard]] bool meetsMinimumMacos() const noexcept {
        return macosMajor > kMinimumMacosMajor ||
               (macosMajor == kMinimumMacosMajor &&
                macosMinor >= kMinimumMacosMinor);
    }
    [[nodiscard]] std::string macosVersion() const;

    // A stable machine-readable reason, or nullopt when valid.
    [[nodiscard]] std::optional<std::string> validationError() const;
    // The same verdict as one line for a person.
    [[nodiscard]] std::optional<std::string> validationMessage() const;
};

} // namespace splash
