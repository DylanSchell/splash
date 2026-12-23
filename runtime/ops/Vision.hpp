#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DenseAttention.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace splash::ops {

inline constexpr uint64_t kBf16Bytes = 2, kFloatBytes = 4;

enum class VisionTower : uint8_t { Qwen, Inkling, MuseGlimmer };

// A vision tower's geometry. The defaults are Qwen3.5's 27 blocks;
// outputHiddenSize, the width of the text model its merger projects into, is
// each family's, its target's hidden size (visionLayout), and a family's
// layout names its tower (QwenHybridLayout::visionTower).
// paddedPatchDimension is the patch embedding's input width as its image
// stores it, padded with zero columns to whole GEMM chunks of 128.
// projectorHiddenSize is the width between a projector's matrices where it
// has three (Muse Glimmer's), 0 for a merger of two. videoPool is the side of
// the average pool a tower that takes a video applies to each of its
// temporal groups' patch grids after its last LayerNorm, before the merge
// (Muse Glimmer's 2: video_compression_ratio 4), 0 for a tower whose text
// models take images alone (Qwen's, which pools no group).
struct VisionLayout final {
  VisionTower tower = VisionTower::Qwen;
  uint32_t depth = 27;
  uint32_t hiddenSize = 1152;
  uint32_t patchDimension = 1536;
  // With zero columns up to whole GEMM chunks.
  uint32_t paddedPatchDimension = 1536;
  uint32_t intermediateSize = 4304;
  uint32_t paddedIntermediateSize = 4352;
  uint32_t mergedHiddenSize = 4608;
  // The text model's hidden size.
  uint32_t outputHiddenSize = 0;
  uint32_t heads = 16;
  uint32_t headDimension = 72;
  uint32_t positionGridSide = 48;
  uint32_t patchSize = 16;
  uint32_t spatialMerge = 2;
  // The width between the matrices of a projector of three; 0 for two.
  uint32_t projectorHiddenSize = 0;
  // The side of the average pool over a video's patch grids; 0 for a tower of images alone.
  uint32_t videoPool = 0;

  bool operator==(const VisionLayout &) const = default;
};

// The tower of clip.vision.projector_type inkling2v.
inline constexpr VisionLayout kInklingVisionLayout{.tower = VisionTower::Inkling,
                                                   .depth = 23,
                                                   .hiddenSize = 1024,
                                                   .patchDimension = 1200,
                                                   .paddedPatchDimension = 1280,
                                                   .intermediateSize = 4096,
                                                   .paddedIntermediateSize = 4096,
                                                   .mergedHiddenSize = 4096,
                                                   .heads = 16,
                                                   .headDimension = 64,
                                                   .positionGridSide = 32,
                                                   .patchSize = 20,
                                                   .spatialMerge = 2};

// The tower of clip.vision.projector_type muse-glimmer-1.5.
inline constexpr VisionLayout kMuseGlimmerVisionLayout{.tower = VisionTower::MuseGlimmer,
                                                       .depth = 50,
                                                       .hiddenSize = 1536,
                                                       .patchDimension = 1176,
                                                       .paddedPatchDimension = 1280,
                                                       .intermediateSize = 8960,
                                                       .paddedIntermediateSize = 8960,
                                                       .mergedHiddenSize = 6144,
                                                       .heads = 16,
                                                       .headDimension = 96,
                                                       .positionGridSide = 32,
                                                       .patchSize = 14,
                                                       .spatialMerge = 2,
                                                       .projectorHiddenSize = 4096,
                                                       .videoPool = 2};

// Whether a Muse Glimmer block attends the whole image instead of each window.
[[nodiscard]] constexpr bool museGlimmerAttendsWhole(uint32_t block, uint32_t depth) noexcept {
  return (block + 1) % 4 == 0 || block == depth - 1;
}

[[nodiscard]] constexpr VisionLayout visionLayout(VisionTower tower, uint32_t outputHiddenSize) noexcept {
  VisionLayout layout = tower == VisionTower::Inkling       ? kInklingVisionLayout
                        : tower == VisionTower::MuseGlimmer ? kMuseGlimmerVisionLayout
                                                            : VisionLayout{};
  layout.outputHiddenSize = outputHiddenSize;
  return layout;
}

// Whether the tower's kernels encode this layout, for a text model of any width; Muse Glimmer's take any depth and
// projector width.
[[nodiscard]] constexpr bool kernelsTake(const VisionLayout &layout) noexcept {
  VisionLayout kernels = visionLayout(layout.tower, layout.outputHiddenSize);
  if (layout.tower == VisionTower::MuseGlimmer && layout.depth && layout.projectorHiddenSize) {
    kernels.depth = layout.depth;
    kernels.projectorHiddenSize = layout.projectorHiddenSize;
  }
  return layout.outputHiddenSize && layout == kernels;
}

// bf16, or projections as their source quantizes them. `values` is set where q and k are stored apart from v, as in
// Muse Glimmer's tower.
struct VisionBlock final {
  LayerNormWeights norm1;
  DenseWeights qkv;
  DenseWeights projection;
  LayerNormWeights norm2;
  DenseWeights upProjection;
  DenseWeights downProjection;
  DenseWeights values{};
};

// bf16, or projections as their source quantizes them. The members with initializers belong to some towers alone.
struct VisionWeights final {
  VisionLayout layout;
  DenseWeights patchEmbedding;
  metal::MetalBuffer positionTable;
  std::vector<VisionBlock> blocks;
  LayerNormWeights mergerNorm;
  DenseWeights mergerUpProjection;
  DenseWeights mergerDownProjection;
  // Two rows: the class token's embedding and its position.
  metal::MetalBuffer classToken{};
  // Norms the embeddings before the blocks.
  LayerNormWeights inputNorm{};
  DenseWeights mergerHiddenProjection{};
};

// The protocol's defaults for RGB pixels in square patches, and the most patches of an image.
inline constexpr uint32_t kImagePatchPixels = 16;
inline constexpr uint32_t kImageChannels = 3;
inline constexpr uint32_t kMaximumImagePatches = 16384;
// The frames of a video's temporal group, which a tower that takes video
// embeds into each patch (its configuration's patch_temporal or
// temporal_patch_size): Qwen's and Muse Glimmer's patch widths hold them, from
// which the loader takes a patch's frames (model::requireVisionLayout).
inline constexpr uint32_t kVideoGroupFrames = 2;
static_assert(kMuseGlimmerVisionLayout.patchDimension == kImageChannels * kVideoGroupFrames *
                                                             kMuseGlimmerVisionLayout.patchSize *
                                                             kMuseGlimmerVisionLayout.patchSize,
              "a Muse Glimmer patch holds a video group's frames");
[[nodiscard]] constexpr uint64_t imagePixelBytes(uint32_t gridHeight, uint32_t gridWidth,
                                                 uint32_t patchPixels) noexcept {
  return uint64_t{gridHeight} * patchPixels * gridWidth * patchPixels * kImageChannels;
}
// Patch-grid sides are multiples of the 2x2 spatial merge. Each merged token
// covers four patches and follows row-major order over the merged grid.
// A grid of two frames is a video's temporal group, whose tower embeds each
// patch across both and pools its patch grid `pool` x `pool` before the
// merge (VisionLayout::videoPool; Qwen's by 1, not at all): its sides are
// multiples of 2 * pool, and each of its tokens covers 4 * pool * pool
// patches.
struct ImageGrid final {
  uint32_t height = 0;
  uint32_t width = 0;
  // The image's own pixels at its top left, before the padding to whole tokens; zero means the whole grid.
  uint32_t contentHeight = 0;
  uint32_t contentWidth = 0;
  // Frames lie back to back; an image has one frame and a pool of 1.
  uint32_t frames = 1;
  uint32_t pool = 1;

  // The bound on the pool keeps 2 * pool from wrapping to 0.
  [[nodiscard]] bool valid() const noexcept {
    if (!frames || frames > kVideoGroupFrames || !pool || pool > kMaximumImagePatches || (frames == 1 && pool != 1))
      return false;
    const uint32_t unit = 2 * pool;
    return height >= unit && width >= unit && height % unit == 0 && width % unit == 0;
  }
  // 64 bits, so that a grid past a patch limit cannot wrap under it.
  [[nodiscard]] uint64_t patches() const noexcept {
    return uint64_t{height} * width;
  }
  [[nodiscard]] uint32_t mergedTokens() const noexcept {
    return (height / (2 * pool)) * (width / (2 * pool));
  }
  // Over all frames, in patches of `patchPixels` a side.
  [[nodiscard]] uint64_t pixelBytes(uint32_t patchPixels) const noexcept {
    return imagePixelBytes(height, width, patchPixels) * frames;
  }
};

// Throws unless the count is a positive multiple of four.
void requireEncoderPatches(uint32_t maximumPatches);

// An encoder's scratch tensors in one allocation, each on whole pages. New buffers are zero-filled, so the padding
// rows that whole tiles read start finite.
class ScratchArena final {
public:
  // Throws on overflow.
  [[nodiscard]] static uint64_t bytes(std::span<const uint64_t> sizes);

  ScratchArena() = default;
  ScratchArena(metal::MetalBackend &backend, std::span<const uint64_t> sizes);

  [[nodiscard]] const metal::MetalBuffer &operator[](uint32_t tensor) const noexcept { return views_[tensor]; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return arena_.allocatedBytes(); }

private:
  metal::MetalBuffer arena_;
  std::vector<metal::MetalBuffer> views_;
};

// encode() appends one image's dispatches, from uint8 RGB pixels to a bf16 row of layout.outputHiddenSize per merged
// token, on one scratch arena for up to maximumPatches.
class ImageEncoder {
public:
  virtual ~ImageEncoder() = default;

  [[nodiscard]] static uint64_t scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);
  // Throws unless the weights are complete for the tower their layout names.
  [[nodiscard]] static std::shared_ptr<ImageEncoder> make(metal::MetalBackend &backend, const VisionWeights &model,
                                                          uint32_t maximumPatches);
  // Creates the pipelines for an image of any size without encoding one; none for a layout the kernels do not take.
  static void preparePipelines(metal::MetalBackend &backend, const VisionWeights &model);

  [[nodiscard]] virtual uint64_t arenaBytes() const noexcept = 0;
  [[nodiscard]] virtual uint32_t maximumPatches() const noexcept = 0;
  virtual void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
                      const metal::MetalBuffer &embeddings) const = 0;
};

// Qwen3.5's tower, from the resized pixels of an image or of a video's group.
// Its projections, LayerNorms and attention are the shared dense operators
// (ops/DenseLinear.hpp, ops/Normalization.hpp, ops/DenseAttention.hpp).
class Vision final : public ImageEncoder {
public:
  [[nodiscard]] static uint64_t
  scratchBytes(const VisionLayout &layout, uint32_t maximumPatches);

  Vision(metal::MetalBackend &backend, const VisionWeights &model,
         uint32_t maximumPatches);
  Vision(const Vision &) = delete;
  Vision &operator=(const Vision &) = delete;

  [[nodiscard]] uint64_t arenaBytes() const noexcept override {
    return arena_.allocatedBytes();
  }
  [[nodiscard]] uint32_t maximumPatches() const noexcept override {
    return maximumPatches_;
  }

  void encode(metal::CommandGraph &graph, ImageGrid grid,
              const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;
  // encode() that calls `tap` once each block is encoded, with the residual
  // stream the block leaves, fp32 [patch][hiddenSize] in the merger's order,
  // for dispatches the caller adds to read it there: Qwen3-VL's DeepStack.
  // The caller may also submit `graph` there and leave it empty.
  using Tap = std::function<void(uint32_t block, const metal::MetalBuffer &hidden)>;
  void encode(metal::CommandGraph &graph, ImageGrid grid,
              const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings, const Tap &tap) const;

private:
  enum class Scratch : uint32_t {
    Patches,
    RopeCos,
    RopeSin,
    Hidden,
    Normalized,
    Qkv,
    Intermediate,
    Queries,
    Keys,
    Values,
    Context,
    Count,
  };

  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return arena_[static_cast<uint32_t>(tensor)];
  }
  const VisionWeights &model_;
  uint32_t maximumPatches_ = 0;
  DenseLinear dense_;
  DenseAttention attention_;
  ScratchArena arena_;
};

} // namespace splash::ops
