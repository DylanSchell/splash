#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// A threadgroup's query rows of one head and its threads, and the keys of one tile.
#define SPLASH_DENSE_ATTENTION_ROWS 32u
#define SPLASH_DENSE_ATTENTION_THREADS 128u
#define SPLASH_DENSE_ATTENTION_KEYS 128u
// The same of the kernel that keeps its scores in matmul2d's lanes. Each of its simdgroups owns 16 of the rows.
#define SPLASH_DENSE_ATTENTION_LANE_ROWS 128u
#define SPLASH_DENSE_ATTENTION_LANE_THREADS 256u
#define SPLASH_DENSE_ATTENTION_LANE_KEYS 64u

// Queries and keys are zero-padded to a multiple of 16 dimensions, the K extent a matmul takes.
inline constexpr uint32_t splash_dense_attention_padded(uint32_t dimensions) {
  return (dimensions + 15u) / 16u * 16u;
}

// The dimensions of a head's values that a threadgroup sums, of which a wider
// head takes two: under Metal's shader validation a tile of 128 columns loses
// values of its last lanes (Apple10, macOS 27.2).
inline constexpr uint32_t splash_dense_attention_columns(uint32_t dimensions) {
  return dimensions > 96u ? dimensions / 2u : dimensions;
}

// The attention of `rows` rows, each over every one of their keys and
// values, or, `bounded`, over those before its own of the kernel's `ends`,
// which start at 1 or more and never fall from one row to the next.
// `queries_per_key` consecutive heads of queries share a head of keys and
// values. Element (head, row, dimension) of a tensor lies head * its head
// stride + row * its row stride + dimension elements from its buffer's start.
struct DenseAttentionParams {
  uint32_t rows;
  float scale;
  uint32_t query_head_stride;
  uint32_t key_head_stride;
  uint32_t value_head_stride;
  uint32_t output_head_stride;
  uint32_t query_row_stride;
  uint32_t key_row_stride;
  uint32_t value_row_stride;
  uint32_t output_row_stride;
  uint32_t queries_per_key;
  uint32_t bounded;
};

static_assert(sizeof(DenseAttentionParams) == 48,
              "dense attention parameters are 48 bytes on both sides");
