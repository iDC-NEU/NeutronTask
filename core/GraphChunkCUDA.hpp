#pragma once

#include "core/DeviceSubStructure.hpp"
#include <torch/csrc/autograd/custom_function.h>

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
