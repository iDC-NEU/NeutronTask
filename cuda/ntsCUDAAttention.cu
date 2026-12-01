#include "ntsCUDA.hpp"
#include <algorithm>
#include <cstdint>

#if CUDA_ENABLE
__global__ void graph_chunk_attention_spmm_kernel(
    const float *input, float *output, const float *weights,
    const int32_t *offsets, const int32_t *indices,
    int64_t output_rows, int64_t width) {
  for (int64_t position = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       position < output_rows * width;
       position += int64_t(blockDim.x) * gridDim.x) {
    const int64_t row = position / width;
    const int64_t feature = position % width;
    float value = 0.0f;
    for (int32_t edge = offsets[row]; edge < offsets[row + 1]; ++edge)
      value += weights[edge] * input[int64_t(indices[edge]) * width + feature];
    output[position] = value;
  }
}

void graph_chunk_attention_spmm(
    const float *input, float *output, const float *weights,
    const int32_t *offsets, const int32_t *indices,
    int64_t output_rows, int64_t width, cudaStream_t stream) {
  if (!output_rows || !width) return;
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>(
      (output_rows * width + threads - 1) / threads, 65535));
  graph_chunk_attention_spmm_kernel<<<blocks, threads, 0, stream>>>(
      input, output, weights, offsets, indices, output_rows, width);
  CHECK_CUDA_RESULT(cudaGetLastError());
}

__global__ void graph_chunk_attention_weight_grad_kernel(
    const float *source, const float *destination_gradient,
    const int32_t *source_rows, const int32_t *destination_rows,
    float *weight_gradient, int64_t edges, int64_t width) {
  for (int64_t edge = blockIdx.x * blockDim.x + threadIdx.x;
       edge < edges; edge += blockDim.x * gridDim.x) {
    const int64_t source_base = int64_t(source_rows[edge]) * width;
    const int64_t destination_base = int64_t(destination_rows[edge]) * width;
    float value = 0.0f;
    for (int64_t feature = 0; feature < width; ++feature)
      value += source[source_base + feature] *
               destination_gradient[destination_base + feature];
    weight_gradient[edge] = value;
  }
}

void graph_chunk_attention_weight_grad(
    const float *source, const float *destination_gradient,
    const int32_t *source_rows, const int32_t *destination_rows,
    float *weight_gradient, int64_t edges, int64_t width,
    cudaStream_t stream) {
  if (!edges) return;
  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>(
      (edges + threads - 1) / threads, 65535));
  graph_chunk_attention_weight_grad_kernel<<<blocks, threads, 0, stream>>>(
      source, destination_gradient, source_rows, destination_rows,
      weight_gradient, edges, width);
  CHECK_CUDA_RESULT(cudaGetLastError());
}
#endif
