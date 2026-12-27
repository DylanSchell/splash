#pragma once

// Source adapter for a Qwen GGUF.

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/ExpertStore.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/TargetImages.hpp"

namespace splash::model {

// The one GGUF of a target directory, or every part of a split one
// (NAME-0000K-of-0000N.gguf, K = 1..N) in split order.
[[nodiscard]] std::vector<std::filesystem::path> findTargetGgufs(const std::filesystem::path &directory);

// How a family's GGUFs plan (GgufTargetLoader): its images, from a GGUF's
// metadata with what streams, its layer images first, `layerImages` of them,
// the first MoE layer's `firstMoeLayer`, each a component of `directory` of
// the model (draft/ for a draft's, DSpark's).
struct GgufTargetPlan final {
  uint32_t layerImages = 0;
  // The first MoE layer, each a component of `directory` of the model (a draft's in draft/).
  uint32_t firstMoeLayer = 0;
  std::function<std::vector<gguf::Image>(const GgufFile &, gguf::PlanOptions)> images;
  std::string directory = "target/";
};
// For families gguf::planImages plans; a family that plans its own declares an overload beside its layout.
template <class Layout> [[nodiscard]] GgufTargetPlan ggufTargetPlan(const Layout &layout) {
  return {layout.layers, layout.leadingDenseLayers,
          [layout](const GgufFile &file, gguf::PlanOptions options) {
            return gguf::planImages(file, Layout::ggufArchitecture, layout, options);
          }};
}

class GgufTargetLoader final : public TargetImages {
public:
  // table.cacheBytes streams the table's rows (streamTable()); experts.memoryBytes streams a MoE
  // target's routed experts (streamedExperts()).
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths, const GgufTargetPlan &plan,
                   SparseRowStoreOptions table = {}, ExpertStoreOptions experts = {},
                   gguf::Float16Weights weights = gguf::Float16Weights::Published,
                   bool ignoreExpertUsedCount = false);

  // None when the table loads.
  [[nodiscard]] std::optional<StreamedTable> streamTable() const;
  [[nodiscard]] const GgufFile &file() const noexcept { return planned_->source.file(); }
  // The row store's options of a streamed table, its memory none where the
  // table loads: a family whose table lies in a file of its own
  // (DeepSeek-V4.1's Engram) streams it through them.
  using TargetImages::tableOptions;
  // The input rotation of a Prism ML GGUF, which planImages checked names
  // every quantized tensor of the target and its token table.
  [[nodiscard]] const std::optional<GgufRotation> &rotation() const noexcept { return file().rotation(); }

private:
  struct Planned {
    explicit Planned(const std::vector<std::filesystem::path> &paths) : source(paths) {}
    OpenGguf source;
    std::vector<gguf::Image> images;
  };
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                   const GgufTargetPlan &plan, SparseRowStoreOptions table, ExpertStoreOptions experts,
                   gguf::Float16Weights weights, bool ignoreExpertUsedCount);

  std::shared_ptr<Planned> planned_;
};

} // namespace splash::model
