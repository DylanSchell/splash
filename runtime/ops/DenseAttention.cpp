#include "DenseAttention.hpp"

#include "metal/abi/DenseAttention.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

uint32_t roundUp(uint32_t value, uint32_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

// The bytes of `tensor` the kernel reaches over `rows` rows of `width`
// dimensions of every head.
void requireTensor(const HeadTensor &tensor, uint32_t heads, uint32_t rows, uint32_t width, const char *what) {
  const uint64_t last = uint64_t{heads - 1} * tensor.headStride + uint64_t{rows - 1} * tensor.rowStride + width;
  requireBytes(tensor.buffer, last * 2, what);
}

// Whether the lanes kernel is instantiated for a head of `dimensions` dimensions.
bool lanesKernelFor(uint32_t dimensions) noexcept {
  return dimensions == 64 || dimensions == 72 || dimensions == 96;
}

} // namespace

DenseAttention::DenseAttention(const DeviceCapabilities &device) noexcept
    : lanes_(KernelCalibration::of(device).matmulLanes == MatmulLanes::Quads) {}

uint32_t DenseAttention::paddedQueries(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_ROWS); }

uint32_t DenseAttention::paddedKeys(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_KEYS); }

void DenseAttention::add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads,
                         uint32_t dimensions, uint32_t rows, float scale, DenseAttentionReach reach) const {
  if (!reach.queriesPerKey || heads % reach.queriesPerKey)
    throw std::invalid_argument("dense attention shares each head of keys among as many heads of queries");
  const uint32_t padded = splash_dense_attention_padded(dimensions), keyHeads = heads / reach.queriesPerKey;
  requireTensor(tensors.queries, heads, paddedQueries(rows), padded, "dense attention query");
  requireTensor(tensors.keys, keyHeads, paddedKeys(rows), padded, "dense attention key");
  requireTensor(tensors.values, keyHeads, paddedKeys(rows), dimensions, "dense attention value");
  requireTensor(tensors.output, heads, rows, dimensions, "dense attention output");
  if (reach.ends) requireBytes(reach.ends, uint64_t{rows} * sizeof(uint32_t), "dense attention ends");
  const DenseAttentionParams params{rows,
                                    scale,
                                    tensors.queries.headStride,
                                    tensors.keys.headStride,
                                    tensors.values.headStride,
                                    tensors.output.headStride,
                                    tensors.queries.rowStride,
                                    tensors.keys.rowStride,
                                    tensors.values.rowStride,
                                    tensors.output.rowStride,
                                    reach.queriesPerKey,
                                    static_cast<bool>(reach.ends)};
  // The lanes kernel keeps its scores in matmul2d's lanes (Apple10, Apple11), for the vision towers' heads alone:
  // it attends every key and holds the head's keys and values with the query's, so it takes the whole reach alone.
  if (lanes_ && lanesKernelFor(dimensions) && !reach.ends && reach.queriesPerKey == 1) {
    graph.add("dense_attention_lanes_" + std::to_string(dimensions),
              {tensors.queries.buffer, tensors.keys.buffer, tensors.values.buffer, tensors.output.buffer}, params,
              {roundUp(rows, SPLASH_DENSE_ATTENTION_LANE_ROWS) / SPLASH_DENSE_ATTENTION_LANE_ROWS, heads, 1},
              {SPLASH_DENSE_ATTENTION_LANE_THREADS, 1, 1});
    return;
  }
  // Without ends the kernel reads none, and the queries bind.
  graph.add("dense_attention_" + std::to_string(dimensions),
            {tensors.queries.buffer, tensors.keys.buffer, tensors.values.buffer, tensors.output.buffer,
             reach.ends ? reach.ends : tensors.queries.buffer},
            params,
            {paddedQueries(rows) / SPLASH_DENSE_ATTENTION_ROWS, heads,
             dimensions / splash_dense_attention_columns(dimensions)},
            {SPLASH_DENSE_ATTENTION_THREADS, 1, 1});
}

} // namespace splash::ops
