#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>

namespace splash::ops {

// bf16; element (head, row, dimension) is at head * headStride + row * rowStride + dimension.
struct HeadTensor final {
  metal::MetalBuffer buffer;
  uint32_t headStride = 0;
  uint32_t rowStride = 0;
};

// Queries and keys pad each head's dimensions with zeros (splash_dense_attention_padded).
struct DenseAttentionTensors final {
  HeadTensor queries, keys, values, output;
};

// Which keys a row of queries attends: every one of the sequence's, or those
// before the row's own of `ends`, uint32 [row], which start at 1 or more and
// never fall: row + 1 is causal attention. And how many consecutive heads of
// queries share a head of keys and values.
struct DenseAttentionReach final {
  metal::MetalBuffer ends{};
  uint32_t queriesPerKey = 1;
};

class DenseAttention final {
public:
  explicit DenseAttention(const DeviceCapabilities &device) noexcept;

  // Whole tiles of 32.
  [[nodiscard]] static uint32_t paddedQueries(uint32_t rows) noexcept;
  // Whole tiles of 128, finite past the rows.
  [[nodiscard]] static uint32_t paddedKeys(uint32_t rows) noexcept;
  // softmax(q k^T scale) v of `rows` rows of `heads` heads of `dimensions`,
  // every row over the keys `reach` gives it, written for the rows alone. The
  // kernel takes heads of 72, 64 or 96, Qwen3.5's, Inkling 2's and Muse
  // Glimmer 1.5's vision towers', and of 128, a diffusion block's.
  // Throws unless every tensor holds what the kernel reaches.
  void add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads, uint32_t dimensions,
           uint32_t rows, float scale, DenseAttentionReach reach = {}) const;

private:
  // The kernel that keeps its scores in matmul2d's lanes.
  bool lanes_;
};

} // namespace splash::ops
