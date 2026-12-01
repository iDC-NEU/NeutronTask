#pragma once

#include "core/DeviceSubStructure.hpp"
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/custom_function.h>
#include <cstdint>
#include <limits>

class GraphChunkEdgeSoftmax
    : public torch::autograd::Function<GraphChunkEdgeSoftmax> {
public:
    static torch::Tensor forward(torch::autograd::AutogradContext *context,
                                 const torch::Tensor &scores,
                                 const torch::Tensor &column_offset) {
        TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == torch::kFloat32 &&
                    scores.dim() == 2 && scores.size(1) == 1 &&
                    scores.is_contiguous(),
                    "Edge softmax requires contiguous CUDA FP32 [edges, 1] scores");
        TORCH_CHECK(column_offset.is_cuda() &&
                    column_offset.scalar_type() == torch::kInt32 &&
                    column_offset.dim() == 1 && column_offset.is_contiguous() &&
                    column_offset.device() == scores.device(),
                    "Edge softmax requires CUDA int32 CSC offsets on the score device");
        TORCH_CHECK(column_offset.numel() > 1 &&
                    column_offset.numel() - 1 <= std::numeric_limits<int32_t>::max() &&
                    scores.size(0) <= std::numeric_limits<int32_t>::max(),
                    "Edge softmax exceeds int32 CUDA indexing");
        c10::cuda::CUDAGuard guard(scores.device());
        auto probabilities = torch::empty_like(scores);
        CHECK_CUDA_RESULT(cudaStreamSynchronize(
            c10::cuda::getCurrentCUDAStream(scores.get_device()).stream()));
        Cuda_Stream stream;
        stream.Edge_Softmax_Forward_Block(
            probabilities.data_ptr<float>(), scores.data_ptr<float>(),
            probabilities.data_ptr<float>(), nullptr,
            reinterpret_cast<VertexId_CUDA *>(column_offset.data_ptr<int32_t>()),
            column_offset.numel() - 1, 1);
        stream.CUDA_DEVICE_SYNCHRONIZE();
        stream.destory_Stream();
        context->save_for_backward({probabilities, column_offset});
        return probabilities;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *context,
        torch::autograd::variable_list gradients) {
        auto saved = context->get_saved_variables();
        auto output_gradient = gradients[0].contiguous();
        c10::cuda::CUDAGuard guard(output_gradient.device());
        auto input_gradient = torch::empty_like(output_gradient);
        CHECK_CUDA_RESULT(cudaStreamSynchronize(
            c10::cuda::getCurrentCUDAStream(output_gradient.get_device()).stream()));
        Cuda_Stream stream;
        stream.Edge_Softmax_Backward_Block(
            input_gradient.data_ptr<float>(), output_gradient.data_ptr<float>(),
            saved[0].data_ptr<float>(), nullptr,
            reinterpret_cast<VertexId_CUDA *>(saved[1].data_ptr<int32_t>()),
            saved[1].numel() - 1, 1);
        stream.CUDA_DEVICE_SYNCHRONIZE();
        stream.destory_Stream();
        return {input_gradient, torch::Tensor()};
    }
};

class GraphChunkPropagation : public torch::autograd::Function<GraphChunkPropagation> {
public:
    static torch::Tensor forward(torch::autograd::AutogradContext *context,
                                 const torch::Tensor &input,
                                 const torch::Tensor &column_offset,
                                 const torch::Tensor &row_indices,
                                 const torch::Tensor &forward_weights,
                                 const torch::Tensor &row_offset,
                                 const torch::Tensor &column_indices,
                                 const torch::Tensor &backward_weights) {
        TORCH_CHECK(input.size(0) == row_offset.numel() - 1,
                    "GraphChunk input does not match its source domain");
        context->save_for_backward({row_offset, column_indices, backward_weights});
        return GraphChunk::spmm_csc(input, column_offset, row_indices, forward_weights);
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *context,
        torch::autograd::variable_list gradients) {
        auto topology = context->get_saved_variables();
        auto gradient = GraphChunk::spmm_csr(gradients[0], topology[0], topology[1], topology[2]);
        return {gradient, torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

class GraphChunkAttentionPropagation
    : public torch::autograd::Function<GraphChunkAttentionPropagation> {
public:
    static torch::Tensor forward(torch::autograd::AutogradContext *context,
                                 const torch::Tensor &input,
                                 const torch::Tensor &attention,
                                 const torch::Tensor &column_offset,
                                 const torch::Tensor &row_indices,
                                 const torch::Tensor &row_offset,
                                 const torch::Tensor &column_indices,
                                 const torch::Tensor &edge_destinations,
                                 const torch::Tensor &csr_edge_ids) {
        TORCH_CHECK(input.is_cuda() && input.scalar_type() == torch::kFloat32 &&
                    input.dim() == 2 && input.is_contiguous(),
                    "Attention propagation requires contiguous CUDA FP32 features");
        TORCH_CHECK(attention.is_cuda() &&
                    attention.scalar_type() == torch::kFloat32 &&
                    attention.dim() == 1 && attention.is_contiguous(),
                    "Attention propagation requires one CUDA FP32 weight per edge");
        for (const auto &indices : {column_offset, row_indices, row_offset,
                                    column_indices, edge_destinations, csr_edge_ids})
            TORCH_CHECK(indices.is_cuda() && indices.device() == input.device() &&
                        indices.scalar_type() == torch::kInt32 &&
                        indices.dim() == 1 && indices.is_contiguous(),
                        "Attention topology must use contiguous CUDA int32 arrays");
        TORCH_CHECK(attention.device() == input.device() &&
                    column_offset.numel() > 0 && row_offset.numel() == input.size(0) + 1 &&
                    row_indices.numel() == attention.numel() &&
                    column_indices.numel() == attention.numel() &&
                    edge_destinations.numel() == attention.numel() &&
                    csr_edge_ids.numel() == attention.numel(),
                    "Attention CSC/CSR topology and weights disagree");
        context->save_for_backward({input, attention, row_indices, row_offset,
                                    column_indices, edge_destinations,
                                    csr_edge_ids});
        c10::cuda::CUDAGuard guard(input.device());
        auto output = torch::empty({column_offset.numel() - 1, input.size(1)},
                                   input.options());
        auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
        graph_chunk_attention_spmm(
            input.data_ptr<float>(), output.data_ptr<float>(),
            attention.data_ptr<float>(), column_offset.data_ptr<int32_t>(),
            row_indices.data_ptr<int32_t>(), output.size(0), input.size(1),
            stream.stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return output;
    }

    static torch::autograd::variable_list backward(
        torch::autograd::AutogradContext *context,
        torch::autograd::variable_list gradients) {
        auto saved = context->get_saved_variables();
        auto upstream = gradients[0].contiguous();
        auto csr_weights = saved[1].index_select(0, saved[6].to(torch::kInt64));
        c10::cuda::CUDAGuard guard(saved[0].device());
        auto stream = c10::cuda::getCurrentCUDAStream(saved[0].get_device());
        auto input_gradient = torch::empty_like(saved[0]);
        graph_chunk_attention_spmm(
            upstream.data_ptr<float>(), input_gradient.data_ptr<float>(),
            csr_weights.data_ptr<float>(), saved[3].data_ptr<int32_t>(),
            saved[4].data_ptr<int32_t>(), input_gradient.size(0),
            input_gradient.size(1), stream.stream());
        auto attention_gradient = torch::empty_like(saved[1]);
        graph_chunk_attention_weight_grad(
            saved[0].data_ptr<float>(), upstream.data_ptr<float>(),
            saved[2].data_ptr<int32_t>(), saved[5].data_ptr<int32_t>(),
            attention_gradient.data_ptr<float>(), saved[1].numel(),
            saved[0].size(1), stream.stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {input_gradient, attention_gradient, torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor()};
    }
};

struct GraphChunkSparseBlock {
    torch::Tensor column_offset;
    torch::Tensor row_indices;
    torch::Tensor forward_weights;
    torch::Tensor row_offset;
    torch::Tensor column_indices;
    torch::Tensor backward_weights;

    GraphChunkSparseBlock to(const torch::Device &device) const {
        return {column_offset.to(device, true), row_indices.to(device, true),
                forward_weights.to(device, true), row_offset.to(device, true),
                column_indices.to(device, true), backward_weights.to(device, true)};
    }

    GraphChunkSparseBlock forward_to(const torch::Device &device) const {
        return {column_offset.to(device, true), row_indices.to(device, true),
                forward_weights.to(device, true), {}, {}, {}};
    }

    GraphChunkSparseBlock backward_to(const torch::Device &device) const {
        return {{}, {}, {}, row_offset.to(device, true),
                column_indices.to(device, true), backward_weights.to(device, true)};
    }

    torch::Tensor propagate(const torch::Tensor &input) const {
        return GraphChunkPropagation::apply(input, column_offset.to(input.device()),
            row_indices.to(input.device()), forward_weights.to(input.device()),
            row_offset.to(input.device()), column_indices.to(input.device()),
            backward_weights.to(input.device()));
    }
};
