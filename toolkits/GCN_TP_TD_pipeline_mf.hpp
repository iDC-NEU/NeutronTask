#pragma once

#include "core/neutronstar.hpp"
#include "core/GraphChunkCUDA.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>
#include <utility>
#include <unistd.h>

// Subgraph fusion for the decoupled GCN training path. A fused group owns a
// contiguous range of the reordered input partitions. Cross-group edges follow
// the base pipeline's induced-subgraph semantics; edges inside a group are kept.
class GCN_TP_TD_pipeline_mf_impl {
  struct Group {
    int first;
    int last;
    int64_t vertices;
    int64_t edges;
    int64_t boundary;
    int64_t incoming_edges;
    uint32_t members;
  };

  struct PairBlock {
    size_t source;
    int64_t edges;
    GraphChunkSparseBlock topology;
    struct AttentionIndex {
      torch::Tensor edge_destinations;
      torch::Tensor csr_edge_ids;
      torch::Tensor global_edge_ids;
      torch::Tensor compact_row_offset;
    } attention;
  };

  struct AttentionTopology {
    std::vector<torch::Tensor> global_column_offsets;
  };

  Graph<Empty> *graph;
  FullyRepGraph *full_rep_graph = nullptr;
  GNNDatum *gnndatum = nullptr;
  std::vector<Parameter *> P;
  Parameter *attention_source_ = nullptr;
  Parameter *attention_destination_ = nullptr;
  bool gat_mode_ = false;
  int iterations;
  int num_devices;
  int num_pipelines;
  int K;
  std::vector<int64_t> offsets_;
  std::vector<Group> groups_;
  int64_t input_dim_ = 0;
  int64_t output_dim_ = 0;
  int t_devices_ = 0;
  int p_devices_ = 0;
  size_t memory_budget_ = 0;

  static torch::Tensor upload_features(const torch::Tensor &host_features,
                                       int64_t first, int64_t count, int device) {
    c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
    auto source = host_features.narrow(0, first, count);
    auto output = torch::empty(source.sizes(),
                               source.options().device(torch::Device(torch::kCUDA, device)));
    auto *source_bytes = reinterpret_cast<const char *>(source.data_ptr<float>());
    const size_t bytes = source.numel() * sizeof(float);
    const auto page_size = sysconf(_SC_PAGESIZE);
    TORCH_CHECK(page_size > 0, "Unable to determine host page size");
    const size_t page = static_cast<size_t>(page_size);
    const auto address = reinterpret_cast<uintptr_t>(source_bytes);
    const auto aligned = address - address % page;
    const auto registered_bytes = (address + bytes - aligned + page - 1) / page * page;
    void *registered = reinterpret_cast<void *>(aligned);
    auto stream = c10::cuda::getCurrentCUDAStream(device).stream();
    const auto status = cudaHostRegister(registered, registered_bytes,
                                         cudaHostRegisterPortable);
    if (status == cudaSuccess) {
      CHECK_CUDA_RESULT(cudaMemcpyAsync(output.data_ptr<float>(), source_bytes,
                                        bytes, cudaMemcpyHostToDevice, stream));
      CHECK_CUDA_RESULT(cudaStreamSynchronize(stream));
      CHECK_CUDA_RESULT(cudaHostUnregister(registered));
    } else {
      cudaGetLastError();
      CHECK_CUDA_RESULT(cudaMemcpy(output.data_ptr<float>(), source_bytes,
                                   bytes, cudaMemcpyHostToDevice));
    }
    return output;
  }

  static int32_t checked_index(int64_t value) {
    TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int32_t>::max(),
                "Fused GraphChunk exceeds int32 CUDA indexing");
    return static_cast<int32_t>(value);
  }

  void generate_random_data() {
    const int64_t vertices = gnndatum->gnnctx->l_v_num;
    const int64_t dimensions = gnndatum->gnnctx->layer_size.front();
    const int64_t labels = gnndatum->gnnctx->label_num;
    TORCH_CHECK(dimensions > 0 && labels > 0,
                "MF random data requires input features and output classes");
    #pragma omp parallel for schedule(static)
    for (int64_t vertex = 0; vertex < vertices; ++vertex) {
      uint32_t state = (static_cast<uint32_t>(vertex) + 1u) * 0x9e3779b9u;
      for (int64_t dimension = 0; dimension < dimensions; ++dimension) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        gnndatum->local_feature[vertex * dimensions + dimension] =
            static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
      }
      gnndatum->local_label[vertex] = state % labels;
      const int split = vertex % 4;
      gnndatum->local_mask[vertex] = split == 0 ? 0 : (split == 3 ? 2 : 1);
    }
  }

  void read_partitions() {
    auto path = graph->config->edge_file;
    auto slash = path.find_last_of('/');
    path = (slash == std::string::npos ? "." : path.substr(0, slash)) +
           "/split_edge/partition.info";
    std::ifstream input(path);
    TORCH_CHECK(input, "Subgraph fusion requires partition metadata: ", path);
    offsets_.push_back(0);
    int id;
    int64_t count;
    while (input >> id >> count) {
      TORCH_CHECK(id == static_cast<int>(offsets_.size()) - 1 && count > 0,
                  "Invalid partition record in ", path);
      offsets_.push_back(offsets_.back() + count);
    }
    TORCH_CHECK(input.eof() && offsets_.size() == static_cast<size_t>(num_pipelines + 1) &&
                offsets_.back() == static_cast<int64_t>(graph->vertices),
                "Partitions must match PIPELINENUM and cover all vertices: ", path);
  }

  Group measure(int first, int last) const {
    const int64_t begin = offsets_[first];
    const int64_t end = offsets_[last];
    std::unordered_set<VertexId> boundary;
    int64_t edges = 0;
    int64_t incoming_edges = 0;
    for (int64_t dst = begin; dst < end; ++dst) {
      for (int64_t e = full_rep_graph->column_offset[dst];
           e < full_rep_graph->column_offset[dst + 1]; ++e) {
        ++incoming_edges;
        auto src = full_rep_graph->row_indices[e];
        if (src >= begin && src < end) ++edges;
        else boundary.insert(src);
      }
    }
    return {first, last, end - begin, edges,
            static_cast<int64_t>(boundary.size()), incoming_edges};
  }

  void reorder_partitions(const std::vector<int> &partition_order) {
    const auto old_offsets = offsets_;
    const int64_t vertices = graph->vertices;
    std::vector<int64_t> new_offsets(num_pipelines + 1, 0);
    std::vector<VertexId> old_to_new(vertices), new_to_old(vertices);
    for (int new_part = 0; new_part < num_pipelines; ++new_part) {
      const int old_part = partition_order[new_part];
      const int64_t count = old_offsets[old_part + 1] - old_offsets[old_part];
      new_offsets[new_part + 1] = new_offsets[new_part] + count;
      for (int64_t row = 0; row < count; ++row) {
        const auto old_id = old_offsets[old_part] + row;
        const auto new_id = new_offsets[new_part] + row;
        old_to_new[old_id] = checked_index(new_id);
        new_to_old[new_id] = checked_index(old_id);
      }
    }
    TORCH_CHECK(new_offsets.back() == vertices,
                "MF partition permutation does not cover all vertices");

    auto *column_offset = new VertexId[vertices + 1];
    column_offset[0] = 0;
    for (int64_t new_id = 0; new_id < vertices; ++new_id) {
      const auto old_id = new_to_old[new_id];
      column_offset[new_id + 1] = column_offset[new_id] +
          full_rep_graph->column_offset[old_id + 1] -
          full_rep_graph->column_offset[old_id];
    }
    auto *row_indices = new VertexId[full_rep_graph->global_edges];
    for (int64_t new_id = 0; new_id < vertices; ++new_id) {
      const auto old_id = new_to_old[new_id];
      for (int64_t edge = full_rep_graph->column_offset[old_id];
           edge < full_rep_graph->column_offset[old_id + 1]; ++edge)
        row_indices[column_offset[new_id] + edge -
                    full_rep_graph->column_offset[old_id]] =
            old_to_new[full_rep_graph->row_indices[edge]];
    }

    const int64_t dimensions = graph->gnnctx->layer_size.front();
    auto *features = new ValueType[vertices * dimensions];
    auto *labels = new long[vertices];
    auto *masks = new int[vertices];
    for (int new_part = 0; new_part < num_pipelines; ++new_part) {
      const int old_part = partition_order[new_part];
      const int64_t count = old_offsets[old_part + 1] - old_offsets[old_part];
      std::memcpy(features + new_offsets[new_part] * dimensions,
                  gnndatum->local_feature + old_offsets[old_part] * dimensions,
                  count * dimensions * sizeof(ValueType));
      std::memcpy(labels + new_offsets[new_part],
                  gnndatum->local_label + old_offsets[old_part],
                  count * sizeof(long));
      std::memcpy(masks + new_offsets[new_part],
                  gnndatum->local_mask + old_offsets[old_part],
                  count * sizeof(int));
    }
    delete[] full_rep_graph->column_offset;
    delete[] full_rep_graph->row_indices;
    full_rep_graph->column_offset = column_offset;
    full_rep_graph->row_indices = row_indices;
    delete[] gnndatum->local_feature;
    delete[] gnndatum->local_label;
    delete[] gnndatum->local_mask;
    gnndatum->local_feature = features;
    gnndatum->local_label = labels;
    gnndatum->local_mask = masks;
    offsets_ = std::move(new_offsets);
  }

  std::vector<std::vector<Group>> measure_groups() const {
    const int partitions = num_pipelines;
    std::vector<std::vector<Group>> candidates(partitions,
                                               std::vector<Group>(partitions + 1));
    if (partitions > 32) {
      for (int first = 0; first < partitions; ++first)
        for (int last = first + 1; last <= partitions; ++last)
          candidates[first][last] = measure(first, last);
      return candidates;
    }

    std::vector<uint8_t> partition_of_vertex(graph->vertices);
    for (int part = 0; part < partitions; ++part)
      std::fill(partition_of_vertex.begin() + offsets_[part],
                partition_of_vertex.begin() + offsets_[part + 1], part);
    std::vector<uint32_t> destination_parts(graph->vertices, 0);
    std::vector<std::vector<int64_t>> pair_edges(
        partitions, std::vector<int64_t>(partitions, 0));
    for (int destination_part = 0; destination_part < partitions;
         ++destination_part)
      for (int64_t dst = offsets_[destination_part];
           dst < offsets_[destination_part + 1]; ++dst)
        for (int64_t edge = full_rep_graph->column_offset[dst];
             edge < full_rep_graph->column_offset[dst + 1]; ++edge) {
          const auto src = full_rep_graph->row_indices[edge];
          destination_parts[src] |= uint32_t(1) << destination_part;
          ++pair_edges[destination_part][partition_of_vertex[src]];
        }

    std::vector<std::vector<int64_t>> edge_prefix(
        partitions + 1, std::vector<int64_t>(partitions + 1, 0));
    for (int dst = 0; dst < partitions; ++dst)
      for (int src = 0; src < partitions; ++src)
        edge_prefix[dst + 1][src + 1] = pair_edges[dst][src] +
            edge_prefix[dst][src + 1] + edge_prefix[dst + 1][src] -
            edge_prefix[dst][src];

    // For a source vertex, an interval needs its embedding from outside only
    // after the first destination partition it reaches and before its own
    // partition enters that interval.
    std::vector<std::vector<int64_t>> boundary_deltas(
        partitions, std::vector<int64_t>(partitions + 2, 0));
    for (size_t src = 0; src < destination_parts.size(); ++src) {
      const auto destinations = destination_parts[src];
      if (!destinations) continue;
      const int own_part = partition_of_vertex[src];
      for (int first = 0; first < partitions; ++first) {
        const auto remaining = destinations >> first;
        if (!remaining) break;
        const int first_destination = first + __builtin_ctz(remaining);
        const int start_last = first_destination + 1;
        if (first <= own_part && start_last > own_part) continue;
        ++boundary_deltas[first][start_last];
        if (first <= own_part) --boundary_deltas[first][own_part + 1];
      }
    }

    for (int first = 0; first < partitions; ++first) {
      int64_t boundary = 0;
      for (int last = first + 1; last <= partitions; ++last) {
        boundary += boundary_deltas[first][last];
        const int64_t internal = edge_prefix[last][last] -
            edge_prefix[first][last] - edge_prefix[last][first] +
            edge_prefix[first][first];
        candidates[first][last] = {
            first, last, offsets_[last] - offsets_[first], internal, boundary,
            full_rep_graph->column_offset[offsets_[last]] -
                full_rep_graph->column_offset[offsets_[first]]};
      }
    }
    if (graph->vertices <= 5000)
      for (int first = 0; first < partitions; ++first)
        for (int last = first + 1; last <= partitions; ++last) {
          const auto direct = measure(first, last);
          const auto &fast = candidates[first][last];
          TORCH_CHECK(fast.vertices == direct.vertices &&
                      fast.edges == direct.edges &&
                      fast.boundary == direct.boundary &&
                      fast.incoming_edges == direct.incoming_edges,
                      "MF group precomputation differs from direct graph scan");
        }
    return candidates;
  }

  bool fits(const Group &group) const {
    // CSC and CSR use int32 indices and FP32 weights. Reserve space for both
    // layouts, propagation states, and every T activation kept by recomputation.
    if (group.vertices > std::numeric_limits<int32_t>::max() ||
        group.incoming_edges > std::numeric_limits<int32_t>::max()) return false;
    const long double topology = 16.0L * group.incoming_edges +
                                 8.0L * (graph->vertices + group.vertices + 2);
    const long double p_state = 4.0L * group.vertices *
        ((output_dim_ + p_devices_ - 1) / p_devices_) * 4 +
        4.0L * group.boundary *
        ((output_dim_ + p_devices_ - 1) / p_devices_);
    const long double t_vertices =
        (group.vertices + t_devices_ - 1) / t_devices_;
    const auto &layers = graph->gnnctx->layer_size;
    const long double layer_outputs = std::accumulate(
        layers.begin() + 1, layers.end(), 0.0L);
    const long double t_state = 4.0L * t_vertices *
        (input_dim_ + 2 * layer_outputs);
    const long double attention_edges = gat_mode_ ?
        48.0L * group.incoming_edges : 0.0L;
    const long double attention_vertices = gat_mode_ ?
        8.0L * t_vertices * K : 0.0L;
    return topology + p_state + attention_edges < memory_budget_ &&
           t_state + attention_vertices < memory_budget_;
  }

  void choose_groups() {
    groups_.clear();
    const auto candidates = measure_groups();
    std::vector<Group> original;
    original.reserve(num_pipelines);
    for (int i = 0; i < num_pipelines; ++i) {
      original.push_back(candidates[i][i + 1]);
      TORCH_CHECK(fits(original.back()), "Partition ", i,
                  " exceeds the MF memory/index budget");
    }

    const auto &layers = graph->gnnctx->layer_size;
    const double mean_dimension = std::accumulate(layers.begin(), layers.end() - 1,
                                                  0.0) / K;
    const double embedding_bytes = 4.0 * K * mean_dimension;
    std::vector<int64_t> boundary_prefix(num_pipelines + 1, 0);
    for (int i = 0; i < num_pipelines; ++i)
      boundary_prefix[i + 1] = boundary_prefix[i] + original[i].boundary;

    // For fixed T/P GPU counts, the inter-GPU tensor volume is proportional
    // to the total vertex count and is identical for every grouping. Eq. (4)
    // therefore reduces to the boundary savings minus replicated topology.
    auto score = [&](const Group &group) {
      int64_t original_boundary = 0;
      if (group.members) {
        for (int part = 0; part < num_pipelines; ++part)
          if (group.members & (uint32_t(1) << part))
            original_boundary += original[part].boundary;
      } else {
        original_boundary = boundary_prefix[group.last] -
                            boundary_prefix[group.first];
      }
      const auto saved_boundary = original_boundary - group.boundary;
      const double expected_active_edges = group.edges +
          0.5 * (group.incoming_edges - group.edges);
      return embedding_bytes * saved_boundary -
             8.0 * (p_devices_ - 1) * expected_active_edges;
    };
    double baseline_score = 0;
    for (const auto &group : original) baseline_score += score(group);
    auto report = [&](double best_score) {
      std::cout << "MFFusion net_saved_bytes="
                << static_cast<int64_t>(best_score - baseline_score)
                << " mean_dimension=" << mean_dimension << std::endl;
      for (const auto &group : groups_)
        std::cout << "MFFusion group=" << group.first << ':' << group.last
                  << " original_members=" << group.members
                  << " vertices=" << group.vertices
                  << " internal_edges=" << group.edges
                  << " boundary_vertices=" << group.boundary
                  << " incoming_edges=" << group.incoming_edges << std::endl;
    };

    // Subset scoring scans each vertex once per candidate. Bound that work
    // for larger partition counts while retaining exact search for four.
    const bool search_subsets = num_pipelines <= 4 ||
        (num_pipelines <= 8 &&
         graph->vertices <= 50000000 / (int64_t(1) << num_pipelines));
    if (search_subsets) {
      const int subsets = 1 << num_pipelines;
      std::vector<uint8_t> partition_of_vertex(graph->vertices);
      for (int part = 0; part < num_pipelines; ++part)
        std::fill(partition_of_vertex.begin() + offsets_[part],
                  partition_of_vertex.begin() + offsets_[part + 1], part);
      std::vector<uint32_t> destination_parts(graph->vertices, 0);
      std::vector<std::vector<int64_t>> pair_edges(
          num_pipelines, std::vector<int64_t>(num_pipelines, 0));
      for (int64_t dst = 0; dst < graph->vertices; ++dst)
        for (int64_t edge = full_rep_graph->column_offset[dst];
             edge < full_rep_graph->column_offset[dst + 1]; ++edge) {
          const auto src = full_rep_graph->row_indices[edge];
          const int destination = partition_of_vertex[dst];
          const int source = partition_of_vertex[src];
          destination_parts[src] |= uint32_t(1) << destination;
          ++pair_edges[destination][source];
        }
      std::vector<Group> candidates_by_subset(subsets);
      for (int members = 1; members < subsets; ++members) {
        Group candidate{0, 0, 0, 0, 0, 0, static_cast<uint32_t>(members)};
        for (int part = 0; part < num_pipelines; ++part)
          if (members & (1 << part)) {
            candidate.vertices += offsets_[part + 1] - offsets_[part];
            candidate.incoming_edges +=
                full_rep_graph->column_offset[offsets_[part + 1]] -
                full_rep_graph->column_offset[offsets_[part]];
            for (int source = 0; source < num_pipelines; ++source)
              if (members & (1 << source))
                candidate.edges += pair_edges[part][source];
          }
        for (size_t src = 0; src < destination_parts.size(); ++src)
          if (!(members & (1 << partition_of_vertex[src])) &&
              (members & destination_parts[src]))
            ++candidate.boundary;
        candidates_by_subset[members] = candidate;
      }

      std::vector<double> best(subsets,
                               -std::numeric_limits<double>::infinity());
      std::vector<int> choice(subsets, 0);
      best[0] = 0;
      for (int members = 1; members < subsets; ++members) {
        const int anchor = members & -members;
        for (int subset = members; subset; subset = (subset - 1) & members) {
          if (!(subset & anchor) || !fits(candidates_by_subset[subset]) ||
              !std::isfinite(best[members ^ subset])) continue;
          const double value = best[members ^ subset] +
                               score(candidates_by_subset[subset]);
          if (value > best[members]) {
            best[members] = value;
            choice[members] = subset;
          }
        }
      }
      const int all = subsets - 1;
      TORCH_CHECK(choice[all], "No feasible MF grouping");
      for (int members = all; members; members ^= choice[members])
        groups_.push_back(candidates_by_subset[choice[members]]);
      std::sort(groups_.begin(), groups_.end(),
                [](const Group &left, const Group &right) {
                  return __builtin_ctz(left.members) <
                         __builtin_ctz(right.members);
                });
      std::vector<int> partition_order;
      for (auto &group : groups_) {
        group.first = partition_order.size();
        for (int part = 0; part < num_pipelines; ++part)
          if (group.members & (uint32_t(1) << part))
            partition_order.push_back(part);
        group.last = partition_order.size();
      }
      TORCH_CHECK(partition_order.size() == static_cast<size_t>(num_pipelines),
                  "MF grouping omitted an original partition");
      if (!std::is_sorted(partition_order.begin(), partition_order.end()))
        reorder_partitions(partition_order);
      std::cout << "MFFusion partition_order=";
      for (int part : partition_order) std::cout << part << ' ';
      std::cout << std::endl;
      report(best[all]);
      return;
    }
    std::vector<double> best(num_pipelines + 1,
                             -std::numeric_limits<double>::infinity());
    std::vector<int> previous(num_pipelines + 1, -1);
    std::vector<Group> selected(num_pipelines + 1);
    best[0] = 0;
    for (int end = 1; end <= num_pipelines; ++end) {
      for (int begin = 0; begin < end; ++begin) {
        if (!std::isfinite(best[begin])) continue;
        auto candidate = candidates[begin][end];
        if (!fits(candidate)) continue;
        auto value = best[begin] + score(candidate);
        if (value > best[end]) {
          best[end] = value;
          previous[end] = begin;
          selected[end] = candidate;
        }
      }
    }
    TORCH_CHECK(previous[num_pipelines] >= 0, "No feasible MF grouping");
    for (int end = num_pipelines; end > 0; end = previous[end])
      groups_.push_back(selected[end]);
    std::reverse(groups_.begin(), groups_.end());

    report(best[num_pipelines]);
  }

  GraphChunkSparseBlock allocate_block(const Group &source,
                                        const Group &destination,
                                        int64_t edges) const {
    TORCH_CHECK(edges <= std::numeric_limits<int32_t>::max(),
                "Fused GraphChunk exceeds int32 CUDA edge indexing");
    auto ints = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    auto floats = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(true);
    return {
        torch::zeros({destination.vertices + 1}, ints),
        torch::empty({edges}, ints),
        torch::empty({edges}, floats),
        torch::zeros({source.vertices + 1}, ints),
        torch::empty({edges}, ints),
        torch::empty({edges}, floats)};
  }

  AttentionTopology prepare_attention_topology(
      std::vector<std::vector<PairBlock>> &blocks,
      const std::vector<std::vector<int32_t>> &boundary_rows) const {
    auto ints = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    AttentionTopology result;
    result.global_column_offsets.reserve(groups_.size());
    for (size_t destination = 0; destination < groups_.size(); ++destination) {
      auto global_offsets = torch::zeros(
          {groups_[destination].vertices + 1}, ints);
      auto *global = global_offsets.data_ptr<int32_t>();
      for (auto &pair : blocks[destination]) {
        auto &index = pair.attention;
        index.edge_destinations = torch::empty({pair.edges}, ints);
        index.csr_edge_ids = torch::empty({pair.edges}, ints);
        index.global_edge_ids = torch::empty({pair.edges}, ints);
        const auto &block = pair.topology;
        const auto *csc = block.column_offset.data_ptr<int32_t>();
        const auto *csr = block.row_offset.data_ptr<int32_t>();
        const auto *source_rows = block.row_indices.data_ptr<int32_t>();
        auto *destinations = index.edge_destinations.data_ptr<int32_t>();
        auto *csr_edge_ids = index.csr_edge_ids.data_ptr<int32_t>();
        std::vector<int32_t> cursor(csr, csr + groups_[pair.source].vertices);
        for (int32_t dst = 0; dst < groups_[destination].vertices; ++dst)
          for (int32_t edge = csc[dst]; edge < csc[dst + 1]; ++edge) {
            destinations[edge] = dst;
            const auto source_row = pair.source == destination ?
                source_rows[edge] : boundary_rows[pair.source][source_rows[edge]];
            const auto slot = cursor[source_row]++;
            csr_edge_ids[slot] = edge;
          }
        for (int64_t row = 0; row < groups_[pair.source].vertices; ++row)
          TORCH_CHECK(cursor[row] == csr[row + 1],
                      "Attention CSR edge mapping disagrees with CSC");
        if (pair.source == destination) {
          index.compact_row_offset = block.row_offset;
        } else {
          index.compact_row_offset = torch::empty(
              {static_cast<int64_t>(boundary_rows[pair.source].size()) + 1}, ints);
          auto *compact = index.compact_row_offset.data_ptr<int32_t>();
          compact[0] = 0;
          for (size_t row = 0; row < boundary_rows[pair.source].size(); ++row)
            compact[row + 1] = csr[boundary_rows[pair.source][row] + 1];
          TORCH_CHECK(compact[boundary_rows[pair.source].size()] == pair.edges,
                      "Attention compact CSR omits cross-group edges");
        }
      }
      int64_t global_edge = 0;
      for (int32_t dst = 0; dst < groups_[destination].vertices; ++dst) {
        for (auto &pair : blocks[destination]) {
          const auto *csc = pair.topology.column_offset.data_ptr<int32_t>();
          auto *global_ids = pair.attention.global_edge_ids.data_ptr<int32_t>();
          for (int32_t edge = csc[dst]; edge < csc[dst + 1]; ++edge)
            global_ids[edge] = checked_index(global_edge++);
        }
        global[dst + 1] = checked_index(global_edge);
      }
      TORCH_CHECK(global_edge == groups_[destination].incoming_edges,
                  "Attention CSC does not cover every incoming edge");
      result.global_column_offsets.push_back(global_offsets);
    }
    return result;
  }

  void choose_task_devices() {
    if (const char *override_count = std::getenv("NTS_MF_T_GPUS")) {
      size_t parsed = 0;
      const auto requested = std::stoull(override_count, &parsed);
      TORCH_CHECK(parsed == std::string(override_count).size() &&
                  requested > 0 && requested < static_cast<size_t>(num_devices) &&
                  num_devices - requested <= output_dim_,
                  "NTS_MF_T_GPUS must leave at least one P GPU and one "
                  "output feature per P GPU");
      t_devices_ = static_cast<int>(requested);
      p_devices_ = num_devices - t_devices_;
      std::cout << "MFSchedule override T=" << t_devices_
                << " P=" << p_devices_ << std::endl;
      return;
    }

    c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, 0));
    const auto total_edges = full_rep_graph->column_offset[graph->vertices];
    const int64_t degree = std::max<int64_t>(
        1, (total_edges + graph->vertices - 1) / graph->vertices);
    int64_t vertices = std::min<int64_t>(graph->vertices,
        std::min<int64_t>(4096, std::max<int64_t>(128, 262144 / degree)));
    while (vertices > 1 && full_rep_graph->column_offset[vertices] > 1048576)
      vertices /= 2;
    const int64_t edges = full_rep_graph->column_offset[vertices];
    TORCH_CHECK(edges > 0, "MF task sample needs at least one graph edge");
    auto cpu_offsets = torch::empty({vertices + 1}, torch::kInt32);
    auto cpu_rows = torch::empty({edges}, torch::kInt32);
    auto cpu_destinations = torch::empty({edges}, torch::kInt32);
    auto cpu_weights = torch::empty({edges}, torch::kFloat32);
    auto cpu_reverse_offsets = torch::zeros({vertices + 1}, torch::kInt32);
    auto cpu_columns = torch::empty({edges}, torch::kInt32);
    auto cpu_reverse_weights = torch::empty({edges}, torch::kFloat32);
    auto *offsets = cpu_offsets.data_ptr<int32_t>();
    auto *rows = cpu_rows.data_ptr<int32_t>();
    auto *destinations = cpu_destinations.data_ptr<int32_t>();
    auto *weights_data = cpu_weights.data_ptr<float>();
    auto *reverse_offsets = cpu_reverse_offsets.data_ptr<int32_t>();
    auto *columns = cpu_columns.data_ptr<int32_t>();
    auto *reverse_weights_data = cpu_reverse_weights.data_ptr<float>();
    for (int64_t vertex = 0; vertex <= vertices; ++vertex)
      offsets[vertex] = checked_index(full_rep_graph->column_offset[vertex]);
    for (int64_t dst = 0; dst < vertices; ++dst)
      for (int64_t edge = offsets[dst]; edge < offsets[dst + 1]; ++edge) {
        const auto src = full_rep_graph->row_indices[edge];
        rows[edge] = checked_index(src % vertices);
        destinations[edge] = checked_index(dst);
        const auto src_degree = full_rep_graph->column_offset[src + 1] -
                                full_rep_graph->column_offset[src];
        const auto dst_degree = offsets[dst + 1] - offsets[dst];
        weights_data[edge] = 1.0f / std::sqrt(double(src_degree) * dst_degree);
        ++reverse_offsets[rows[edge] + 1];
      }
    for (int64_t vertex = 1; vertex <= vertices; ++vertex)
      reverse_offsets[vertex] += reverse_offsets[vertex - 1];
    std::vector<int32_t> cursor(reverse_offsets, reverse_offsets + vertices);
    for (int32_t vertex = 0; vertex < vertices; ++vertex)
      for (int32_t edge = offsets[vertex]; edge < offsets[vertex + 1]; ++edge) {
        const auto slot = cursor[rows[edge]]++;
        columns[slot] = vertex;
        reverse_weights_data[slot] = weights_data[edge];
      }

    auto cuda0 = torch::Device(torch::kCUDA, 0);
    auto csc = cpu_offsets.to(cuda0);
    auto source_rows = cpu_rows.to(cuda0);
    auto destination_per_edge = cpu_destinations.to(cuda0);
    auto forward_weights = cpu_weights.to(cuda0);
    auto csr = cpu_reverse_offsets.to(cuda0);
    auto destination_rows = cpu_columns.to(cuda0);
    auto reverse_weights = cpu_reverse_weights.to(cuda0);
    auto feature = torch::rand({vertices, input_dim_},
                               torch::TensorOptions().device(cuda0));
    auto embedding = torch::rand({vertices, output_dim_},
                                 torch::TensorOptions().device(cuda0));
    auto sample_attention_spmm = [&](const torch::Tensor &input,
                                     const torch::Tensor &edge_weights,
                                     const torch::Tensor &row_offsets,
                                     const torch::Tensor &indices) {
      auto output = torch::empty_like(input);
      graph_chunk_attention_spmm(
          input.data_ptr<float>(), output.data_ptr<float>(),
          edge_weights.data_ptr<float>(), row_offsets.data_ptr<int32_t>(),
          indices.data_ptr<int32_t>(), vertices, output_dim_,
          c10::cuda::getCurrentCUDAStream(0).stream());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return output;
    };
    std::vector<torch::Tensor> weights;
    for (auto *parameter : P)
      weights.push_back(parameter->W.detach().clone().set_requires_grad(true));
    torch::Tensor source_attention_weight;
    torch::Tensor destination_attention_weight;
    if (gat_mode_) {
      source_attention_weight = attention_source_->W.detach().clone()
          .set_requires_grad(true);
      destination_attention_weight = attention_destination_->W.detach().clone()
          .set_requires_grad(true);
    }

    std::vector<double> t_samples, p_samples;
    for (int trial = 0; trial < 4; ++trial) {
      CHECK_CUDA_RESULT(cudaDeviceSynchronize());
      auto start = std::chrono::steady_clock::now();
      {
        torch::NoGradGuard no_grad;
        auto value = feature;
        for (const auto &weight : weights)
          value = torch::relu(value.mm(weight));
        if (gat_mode_) {
          value.mm(source_attention_weight);
          value.mm(destination_attention_weight);
        }
      }
      auto value = feature;
      for (const auto &weight : weights)
        value = torch::relu(value.mm(weight));
      auto task_loss = value.sum();
      if (gat_mode_)
        task_loss = task_loss + value.mm(source_attention_weight).sum() +
                    value.mm(destination_attention_weight).sum();
      task_loss.backward();
      CHECK_CUDA_RESULT(cudaDeviceSynchronize());
      const auto t_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count();
      for (auto &weight : weights) weight.grad().zero_();
      if (gat_mode_) {
        source_attention_weight.grad().zero_();
        destination_attention_weight.grad().zero_();
      }

      CHECK_CUDA_RESULT(cudaDeviceSynchronize());
      start = std::chrono::steady_clock::now();
      {
        torch::NoGradGuard no_grad;
        auto propagated = embedding;
        for (int layer = 0; layer < K; ++layer) {
          if (gat_mode_) {
            auto scores = torch::randn({edges, 1},
                                       torch::TensorOptions().device(cuda0));
            auto attention = GraphChunkEdgeSoftmax::apply(scores, csc).view({-1});
            propagated = sample_attention_spmm(
                propagated, attention, csc, source_rows);
          } else {
            propagated = GraphChunk::spmm_csc(
                propagated, csc, source_rows, forward_weights);
          }
        }
        if (gat_mode_) {
          auto edge_grad = torch::empty({edges},
              torch::TensorOptions().device(cuda0));
          graph_chunk_attention_weight_grad(
              embedding.data_ptr<float>(), propagated.data_ptr<float>(),
              source_rows.data_ptr<int32_t>(),
              destination_per_edge.data_ptr<int32_t>(),
              edge_grad.data_ptr<float>(), edges, output_dim_,
              c10::cuda::getCurrentCUDAStream(0).stream());
          C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        for (int layer = 0; layer < K; ++layer)
          propagated = gat_mode_ ? sample_attention_spmm(
              propagated, reverse_weights, csr, destination_rows) :
              GraphChunk::spmm_csr(
                  propagated, csr, destination_rows, reverse_weights);
      }
      CHECK_CUDA_RESULT(cudaDeviceSynchronize());
      const auto p_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count();
      if (trial) {
        t_samples.push_back(t_seconds);
        p_samples.push_back(p_seconds);
      }
    }
    std::sort(t_samples.begin(), t_samples.end());
    std::sort(p_samples.begin(), p_samples.end());
    const auto t_seconds = t_samples[1];
    const auto p_seconds = p_samples[1];
    TORCH_CHECK(std::isfinite(t_seconds) && std::isfinite(p_seconds) &&
                t_seconds > 0 && p_seconds > 0,
                "MF task timing did not produce a valid allocation");
    const int max_p_devices = static_cast<int>(
        std::min<int64_t>(num_devices - 1, output_dim_));
    p_devices_ = std::max(1, std::min(max_p_devices,
        static_cast<int>(std::lround(
            num_devices * p_seconds / (t_seconds + p_seconds)))));
    t_devices_ = num_devices - p_devices_;
    std::cout << "MFSchedule sampled_vertices=" << vertices
              << " sampled_edges=" << edges << " T=" << t_seconds
              << " P=" << p_seconds << " T_gpus=" << t_devices_
              << " P_gpus=" << p_devices_ << std::endl;
  }

  void train_gat_groups(
      const std::vector<std::vector<PairBlock>> &blocks,
      const std::vector<torch::Tensor> &boundary_indices,
      const AttentionTopology &attention_topology) {
    using Slices = std::vector<torch::Tensor>;
    struct Transformed {
      std::vector<Slices> features;
      Slices source_score_shards;
      Slices destination_score_shards;
      torch::Tensor boundary_source_scores;
    };
    struct TransformShard {
      Slices features;
      torch::Tensor source_scores;
      torch::Tensor destination_scores;
    };
    struct DevicePair {
      GraphChunkSparseBlock topology;
      torch::Tensor source_rows;
      torch::Tensor edge_destinations;
      torch::Tensor destinations;
      torch::Tensor csr_edge_ids;
      torch::Tensor global_ids;
    };
    struct DeviceTopology {
      torch::Tensor global_offsets;
      std::vector<DevicePair> pairs;
    };
    struct LayerResult {
      torch::Tensor output;
      torch::Tensor own_input;
      torch::Tensor own_source_scores;
      torch::Tensor own_destination_scores;
      Slices cross_inputs;
      Slices cross_source_scores;
    };
    auto feature = torch::from_blob(gnndatum->local_feature,
        {static_cast<int64_t>(graph->vertices), input_dim_}, torch::kFloat32);
    auto labels = torch::from_blob(gnndatum->local_label,
        {static_cast<int64_t>(graph->vertices)}, torch::kInt64);
    auto masks = torch::from_blob(gnndatum->local_mask,
        {static_cast<int64_t>(graph->vertices)}, torch::kInt32);
    const auto train_total = masks.eq(0).sum().item<int64_t>();
    TORCH_CHECK(train_total > 0, "MF GAT requires training vertices");
    auto transform_group = [&](size_t group_index) {
      torch::NoGradGuard no_grad;
      const auto &group = groups_[group_index];
      const auto first = offsets_[group.first];
      Transformed result;
      result.features.resize(t_devices_);
      result.source_score_shards.resize(t_devices_);
      result.destination_score_shards.resize(t_devices_);
      result.boundary_source_scores = torch::empty(
          {boundary_indices[group_index].numel(), K}, torch::kFloat32);
      std::vector<std::future<TransformShard>> workers;
      for (int t = 0; t < t_devices_; ++t) {
        const auto begin = group.vertices * t / t_devices_;
        const auto end = group.vertices * (t + 1) / t_devices_;
        if (begin == end) continue;
        workers.emplace_back(std::async(std::launch::async,
            [&, t, begin, end, first]() {
              torch::NoGradGuard no_grad_worker;
              c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, t));
              auto encoded = upload_features(feature, first + begin, end - begin, t);
              for (auto *parameter : P)
                encoded = torch::relu(encoded.mm(
                    parameter->W.to(torch::Device(torch::kCUDA, t))));
              TransformShard shard;
              shard.source_scores = encoded.mm(attention_source_->W.to(
                  torch::Device(torch::kCUDA, t)));
              shard.destination_scores = encoded.mm(attention_destination_->W.to(
                  torch::Device(torch::kCUDA, t)));
              for (int p = 0; p < p_devices_; ++p) {
                const auto col = output_dim_ * p / p_devices_;
                const auto width = output_dim_ * (p + 1) / p_devices_ - col;
                shard.features.push_back(encoded.narrow(1, col, width).contiguous());
              }
              return shard;
            }));
      }
      int worker = 0;
      for (int t = 0; t < t_devices_; ++t) {
        const auto begin = group.vertices * t / t_devices_;
        const auto end = group.vertices * (t + 1) / t_devices_;
        if (begin == end) continue;
        auto shard = workers[worker++].get();
        result.features[t] = std::move(shard.features);
        result.source_score_shards[t] = std::move(shard.source_scores);
        result.destination_score_shards[t] = std::move(shard.destination_scores);
        const auto boundary_count = boundary_indices[group_index].numel();
        if (boundary_count) {
          const auto *boundary = boundary_indices[group_index].data_ptr<int64_t>();
          const auto *first_row = std::lower_bound(boundary, boundary + boundary_count,
                                                  begin);
          const auto *last_row = std::lower_bound(first_row, boundary + boundary_count,
                                                 end);
          const auto rows = last_row - first_row;
          if (rows) {
            auto local = torch::empty({rows}, torch::kInt64);
            auto *local_data = local.data_ptr<int64_t>();
            for (int64_t row = 0; row < rows; ++row)
              local_data[row] = first_row[row] - begin;
            c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, t));
            result.boundary_source_scores.narrow(0, first_row - boundary, rows)
                .copy_(result.source_score_shards[t].index_select(
                    0, local.to(torch::Device(torch::kCUDA, t))).cpu());
          }
        }
      }
      return result;
    };
    auto assemble = [&](const Transformed &transformed, size_t group_index,
                        int p) {
      const int device = t_devices_ + p;
      c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
      const auto &group = groups_[group_index];
      const auto width = output_dim_ * (p + 1) / p_devices_ -
                         output_dim_ * p / p_devices_;
      auto output = torch::empty({group.vertices, width},
          torch::TensorOptions().dtype(torch::kFloat32)
              .device(torch::Device(torch::kCUDA, device)));
      for (int t = 0; t < t_devices_; ++t) {
        const auto begin = group.vertices * t / t_devices_;
        const auto end = group.vertices * (t + 1) / t_devices_;
        if (begin != end)
          output.narrow(0, begin, end - begin).copy_(transformed.features[t][p]);
      }
      return output;
    };
    auto assemble_scores = [&](const Transformed &transformed,
                               size_t group_index, int p) {
      const int device = t_devices_ + p;
      c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
      const auto &group = groups_[group_index];
      auto options = torch::TensorOptions().dtype(torch::kFloat32)
          .device(torch::Device(torch::kCUDA, device));
      auto source = torch::empty({group.vertices, K}, options);
      auto destination = torch::empty({group.vertices, K}, options);
      for (int t = 0; t < t_devices_; ++t) {
        const auto begin = group.vertices * t / t_devices_;
        const auto end = group.vertices * (t + 1) / t_devices_;
        if (begin == end) continue;
        source.narrow(0, begin, end - begin)
            .copy_(transformed.source_score_shards[t]);
        destination.narrow(0, begin, end - begin)
            .copy_(transformed.destination_score_shards[t]);
      }
      return std::make_pair(source, destination);
    };
    std::mt19937 shuffle(0);
    std::vector<size_t> order(groups_.size());
    std::iota(order.begin(), order.end(), 0);
    for (int epoch = 0; epoch < iterations; ++epoch) {
      std::shuffle(order.begin(), order.end(), shuffle);
      std::vector<size_t> rank(groups_.size());
      for (size_t step = 0; step < order.size(); ++step) rank[order[step]] = step;
      std::vector<std::vector<Slices>> cache(
          groups_.size(), std::vector<Slices>(K, Slices(p_devices_)));
      std::vector<torch::Tensor> source_score_cache(groups_.size());
      std::vector<torch::Tensor> source_score_grads(groups_.size());
      std::vector<torch::Tensor> destination_score_grads(groups_.size());
      std::vector<std::vector<Slices>> gradients(
          groups_.size(), std::vector<Slices>(K + 1, Slices(p_devices_)));
      for (auto *parameter : P) parameter->zero_grad();
      attention_source_->zero_grad();
      attention_destination_->zero_grad();
      auto upload_topology = [&](size_t group_index, int p) {
        const int device = t_devices_ + p;
        c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
        auto gpu = torch::Device(torch::kCUDA, device);
        DeviceTopology result;
        result.global_offsets = attention_topology.global_column_offsets[group_index]
            .to(gpu);
        result.pairs.resize(blocks[group_index].size());
        for (size_t b = 0; b < blocks[group_index].size(); ++b) {
          const auto &pair = blocks[group_index][b];
          if (rank[pair.source] > rank[group_index]) continue;
          auto &entry = result.pairs[b];
          entry.topology = {
              pair.topology.column_offset.to(gpu),
              pair.topology.row_indices.to(gpu), {},
              pair.attention.compact_row_offset.to(gpu),
              pair.topology.column_indices.to(gpu), {}};
          entry.source_rows = entry.topology.row_indices.to(torch::kInt64);
          entry.edge_destinations = pair.attention.edge_destinations.to(gpu);
          entry.destinations = entry.edge_destinations.to(torch::kInt64);
          entry.csr_edge_ids = pair.attention.csr_edge_ids.to(gpu);
          entry.global_ids = pair.attention.global_edge_ids.to(gpu)
              .to(torch::kInt64);
        }
        return result;
      };
      auto run_layer = [&](size_t group_index, int layer, int p,
                           torch::Tensor own_input,
                           torch::Tensor own_source_scores,
                           torch::Tensor own_destination_scores,
                           const DeviceTopology &topology, bool track) {
        const int device = t_devices_ + p;
        c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
        const auto &group = groups_[group_index];
        if (track) {
          own_input = own_input.detach().requires_grad_(true);
          own_source_scores = own_source_scores.detach().requires_grad_(true);
          own_destination_scores = own_destination_scores.detach().requires_grad_(true);
        }
        LayerResult result;
        result.own_input = own_input;
        result.own_source_scores = own_source_scores;
        result.own_destination_scores = own_destination_scores;
        result.cross_inputs.resize(blocks[group_index].size());
        result.cross_source_scores.resize(blocks[group_index].size());
        auto logits = torch::full({groups_[group_index].incoming_edges, 1},
            -std::numeric_limits<float>::infinity(), own_input.options());
        for (size_t b = 0; b < blocks[group_index].size(); ++b) {
          const auto source = blocks[group_index][b].source;
          if (rank[source] > rank[group_index]) continue;
          const auto &entry = topology.pairs[b];
          auto source_scores = source == group_index ? own_source_scores :
              source_score_cache[source].narrow(1, layer, 1)
                  .to(torch::Device(torch::kCUDA, device));
          if (track && source != group_index)
            source_scores = source_scores.detach().requires_grad_(true);
          result.cross_source_scores[b] = source == group_index ?
              torch::Tensor() : source_scores;
          auto scores = torch::leaky_relu(
              source_scores.index_select(0, entry.source_rows) +
              own_destination_scores.index_select(0, entry.destinations), 0.2);
          logits.index_copy_(0, entry.global_ids, scores);
        }
        auto attention = GraphChunkEdgeSoftmax::apply(
            logits, topology.global_offsets).view({-1});
        const auto width = own_input.size(1);
        result.output = torch::zeros({group.vertices, width}, own_input.options());
        for (size_t b = 0; b < blocks[group_index].size(); ++b) {
          const auto source = blocks[group_index][b].source;
          if (rank[source] > rank[group_index]) continue;
          const auto &entry = topology.pairs[b];
          auto source_input = source == group_index ? own_input :
              cache[source][layer][p].to(torch::Device(torch::kCUDA, device));
          if (track && source != group_index)
            source_input = source_input.detach().requires_grad_(true);
          result.cross_inputs[b] = source == group_index ?
              torch::Tensor() : source_input;
          auto local_attention = attention.index_select(0, entry.global_ids);
          result.output = result.output + GraphChunkAttentionPropagation::apply(
              source_input, local_attention, entry.topology.column_offset,
              entry.topology.row_indices, entry.topology.row_offset,
              entry.topology.column_indices,
              entry.edge_destinations, entry.csr_edge_ids);
        }
        return result;
      };
      auto add_gradient = [&](size_t group_index, int layer, int p,
                              const torch::Tensor &value,
                              const torch::Tensor &indices = torch::Tensor()) {
        if (!value.defined()) return;
        auto &target = gradients[group_index][layer][p];
        if (!target.defined())
          target = torch::zeros({groups_[group_index].vertices, value.size(1)},
                                torch::kFloat32);
        if (indices.defined()) target.index_add_(0, indices, value.cpu());
        else target.add_(value.cpu());
      };
      auto add_score_gradient = [&](std::vector<torch::Tensor> &targets,
                                    size_t group_index, int layer,
                                    const torch::Tensor &value,
                                    const torch::Tensor &indices = torch::Tensor()) {
        if (!value.defined()) return;
        auto &target = targets[group_index];
        if (!target.defined())
          target = torch::zeros({groups_[group_index].vertices, K},
                                torch::kFloat32);
        auto column = target.select(1, layer);
        if (indices.defined())
          column.index_add_(0, indices, value.cpu().view({-1}));
        else column.add_(value.cpu().view({-1}));
      };
      double correct[3] = {0, 0, 0};
      double counts[3] = {0, 0, 0};
      auto started = std::chrono::steady_clock::now();
      auto pending = std::async(std::launch::async, transform_group, order.front());
      for (size_t step = 0; step < order.size(); ++step) {
        const auto group_index = order[step];
        const auto &group = groups_[group_index];
        auto transformed = pending.get();
        if (step + 1 < order.size())
          pending = std::async(std::launch::async, transform_group, order[step + 1]);
        source_score_cache[group_index] = transformed.boundary_source_scores;
        std::vector<torch::Tensor> logits_slices;
        for (int p = 0; p < p_devices_; ++p) {
          torch::NoGradGuard no_grad;
          const int device = t_devices_ + p;
          c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
          auto topology = upload_topology(group_index, p);
          auto own = assemble(transformed, group_index, p);
          auto scores = assemble_scores(transformed, group_index, p);
          cache[group_index][0][p] = own.index_select(0,
              boundary_indices[group_index].to(own.device())).cpu();
          for (int layer = 0; layer < K; ++layer) {
            auto src = scores.first.narrow(1, layer, 1);
            auto dst = scores.second.narrow(1, layer, 1);
            own = run_layer(group_index, layer, p, own, src, dst,
                            topology, false).output;
            if (layer + 1 < K)
              cache[group_index][layer + 1][p] = own.index_select(0,
                  boundary_indices[group_index].to(own.device())).cpu();
          }
          logits_slices.push_back(own.to(torch::Device(torch::kCUDA, 0)));
        }
        c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, 0));
        auto logits = torch::cat(logits_slices, 1);
        const auto first = offsets_[group.first];
        auto group_labels = labels.narrow(0, first, group.vertices).to(logits.device());
        auto group_masks = masks.narrow(0, first, group.vertices).to(logits.device());
        for (int split = 0; split < 3; ++split) {
          auto selected = group_masks.eq(split).nonzero().view({-1});
          counts[split] += selected.numel();
          if (selected.numel())
            correct[split] += logits.index_select(0, selected).argmax(1)
                .eq(group_labels.index_select(0, selected)).sum().item<int64_t>();
        }
        auto selected = group_masks.eq(0).nonzero().view({-1});
        if (selected.numel()) {
          auto leaf = logits.detach().requires_grad_(true);
          auto loss = torch::nll_loss(leaf.index_select(0, selected).log_softmax(1),
                                      group_labels.index_select(0, selected), {},
                                      torch::Reduction::Sum) / train_total;
          loss.backward();
          for (int p = 0; p < p_devices_; ++p) {
            const auto col = output_dim_ * p / p_devices_;
            const auto width = output_dim_ * (p + 1) / p_devices_ - col;
            gradients[group_index][K][p] = leaf.grad().narrow(1, col, width)
                .contiguous().cpu();
          }
        }
      }
      for (auto step = order.rbegin(); step != order.rend(); ++step) {
        const auto group_index = *step;
        const auto &group = groups_[group_index];
        auto transformed = transform_group(group_index);
        std::vector<DeviceTopology> backward_topology;
        std::vector<std::pair<torch::Tensor, torch::Tensor>> backward_scores;
        for (int p = 0; p < p_devices_; ++p)
          backward_topology.push_back(upload_topology(group_index, p));
        for (int p = 0; p < p_devices_; ++p)
          backward_scores.push_back(assemble_scores(transformed, group_index, p));
        for (int layer = K - 1; layer >= 0; --layer) {
          for (int p = 0; p < p_devices_; ++p) {
            if (!gradients[group_index][layer + 1][p].defined()) continue;
            const int device = t_devices_ + p;
            c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
            const auto &topology = backward_topology[p];
            auto own = assemble(transformed, group_index, p);
            {
              torch::NoGradGuard no_grad;
              for (int previous = 0; previous < layer; ++previous) {
                auto src = backward_scores[p].first.narrow(1, previous, 1);
                auto dst = backward_scores[p].second.narrow(1, previous, 1);
                own = run_layer(group_index, previous, p, own, src, dst,
                                topology, false).output;
              }
            }
            auto src = backward_scores[p].first.narrow(1, layer, 1);
            auto dst = backward_scores[p].second.narrow(1, layer, 1);
            auto result = run_layer(group_index, layer, p, own, src, dst,
                                    topology, true);
            if (!result.output.requires_grad()) continue;
            result.output.backward(gradients[group_index][layer + 1][p]
                .to(result.output.device()));
            add_gradient(group_index, layer, p, result.own_input.grad());
            add_score_gradient(source_score_grads, group_index, layer,
                               result.own_source_scores.grad());
            add_score_gradient(destination_score_grads, group_index, layer,
                               result.own_destination_scores.grad());
            for (size_t b = 0; b < blocks[group_index].size(); ++b) {
              const auto source = blocks[group_index][b].source;
              if (source == group_index || rank[source] > rank[group_index]) continue;
              add_gradient(source, layer, p, result.cross_inputs[b].grad(),
                           boundary_indices[source]);
              add_score_gradient(source_score_grads, source, layer,
                  result.cross_source_scores[b].grad(), boundary_indices[source]);
            }
          }
        }
        for (int t = 0; t < t_devices_; ++t) {
          const auto begin = group.vertices * t / t_devices_;
          const auto end = group.vertices * (t + 1) / t_devices_;
          if (begin == end) continue;
          c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, t));
          auto encoded = upload_features(feature,
              offsets_[group.first] + begin, end - begin, t);
          for (auto *parameter : P)
            encoded = torch::relu(encoded.mm(
                parameter->W.to(torch::Device(torch::kCUDA, t))));
          auto src = encoded.mm(attention_source_->W.to(
              torch::Device(torch::kCUDA, t)));
          auto dst = encoded.mm(attention_destination_->W.to(
              torch::Device(torch::kCUDA, t)));
          Slices embedding_grads;
          for (int p = 0; p < p_devices_; ++p) {
            const auto width = output_dim_ * (p + 1) / p_devices_ -
                               output_dim_ * p / p_devices_;
            auto gradient = gradients[group_index][0][p].defined() ?
                gradients[group_index][0][p].narrow(0, begin, end - begin) :
                torch::zeros({end - begin, width}, torch::kFloat32);
            embedding_grads.push_back(gradient.to(encoded.device()));
          }
          auto source_grad = source_score_grads[group_index].defined() ?
              source_score_grads[group_index].narrow(0, begin, end - begin) :
              torch::zeros({end - begin, K}, torch::kFloat32);
          auto destination_grad = destination_score_grads[group_index].defined() ?
              destination_score_grads[group_index].narrow(0, begin, end - begin) :
              torch::zeros({end - begin, K}, torch::kFloat32);
          auto surrogate = (encoded * torch::cat(embedding_grads, 1)).sum() +
              (src * source_grad.to(src.device())).sum() +
              (dst * destination_grad.to(dst.device())).sum();
          surrogate.backward();
        }
        gradients[group_index].clear();
        source_score_grads[group_index] = torch::Tensor();
        destination_score_grads[group_index] = torch::Tensor();
      }
      for (auto *parameter : P) {
        TORCH_CHECK(parameter->W.grad().defined(), "MF GAT T gradient missing");
        parameter->reset_gradient(parameter->W.grad());
        parameter->learnG_with_decay_Adam();
        parameter->next();
      }
      for (auto *parameter : {attention_source_, attention_destination_}) {
        TORCH_CHECK(parameter->W.grad().defined(), "MF GAT attention gradient missing");
        parameter->reset_gradient(parameter->W.grad());
        parameter->learnG_with_decay_Adam();
        parameter->next();
      }
      for (int device = 0; device < num_devices; ++device) {
        c10::cuda::CUDAGuard guard(device);
        CHECK_CUDA_RESULT(cudaDeviceSynchronize());
      }
      const auto seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - started).count();
      std::cout << "GNNmini::Running.MF.GAT.Epoch[" << epoch << "]:Times["
                << seconds << "(s)] train=" << correct[0] / counts[0]
                << " val=" << (counts[1] ? correct[1] / counts[1] : 0)
                << " test=" << (counts[2] ? correct[2] / counts[2] : 0)
                << std::endl;
    }
  }

  void train_groups() {
    c10::cuda::CUDAGuard gpu0(torch::Device(torch::kCUDA, 0));
    std::vector<int32_t> vertex_group(graph->vertices);
    for (size_t group = 0; group < groups_.size(); ++group)
      for (int64_t vertex = offsets_[groups_[group].first];
           vertex < offsets_[groups_[group].last]; ++vertex)
        vertex_group[vertex] = checked_index(group);
    std::vector<uint8_t> boundary_flags(graph->vertices, 0);
    std::vector<std::vector<int64_t>> pair_edges(
        groups_.size(), std::vector<int64_t>(groups_.size(), 0));
    for (int64_t dst = 0; dst < graph->vertices; ++dst)
      for (int64_t edge = full_rep_graph->column_offset[dst];
           edge < full_rep_graph->column_offset[dst + 1]; ++edge) {
        const auto src = full_rep_graph->row_indices[edge];
        ++pair_edges[vertex_group[dst]][vertex_group[src]];
        if (vertex_group[src] != vertex_group[dst]) boundary_flags[src] = 1;
      }
    std::vector<std::vector<int32_t>> boundary_rows(groups_.size());
    std::vector<std::vector<int32_t>> boundary_lookup(groups_.size());
    std::vector<torch::Tensor> boundary_indices(groups_.size());
    for (size_t source = 0; source < groups_.size(); ++source) {
      const auto first = offsets_[groups_[source].first];
      boundary_lookup[source].resize(groups_[source].vertices, -1);
      for (int64_t row = 0; row < groups_[source].vertices; ++row)
        if (boundary_flags[first + row]) {
          boundary_lookup[source][row] = checked_index(boundary_rows[source].size());
          boundary_rows[source].push_back(checked_index(row));
        }
      auto indices = torch::empty(
          {static_cast<int64_t>(boundary_rows[source].size())}, torch::kInt64);
      auto *data = indices.data_ptr<int64_t>();
      for (size_t row = 0; row < boundary_rows[source].size(); ++row)
        data[row] = boundary_rows[source][row];
      boundary_indices[source] = indices;
    }
    struct BuildPointers {
      int32_t *csc = nullptr;
      int32_t *rows = nullptr;
      float *weights = nullptr;
      int32_t *csr = nullptr;
      int32_t *columns = nullptr;
      float *reverse_weights = nullptr;
      int32_t cursor = 0;
    };
    std::vector<std::vector<BuildPointers>> pointers(
        groups_.size(), std::vector<BuildPointers>(groups_.size()));
    std::vector<std::vector<PairBlock>> blocks(groups_.size());
    for (size_t destination = 0; destination < groups_.size(); ++destination)
      for (size_t source = 0; source < groups_.size(); ++source) {
        const auto edges = pair_edges[destination][source];
        if (!edges) continue;
        blocks[destination].push_back({source, edges,
            allocate_block(groups_[source], groups_[destination], edges)});
        const auto &block = blocks[destination].back().topology;
        pointers[destination][source] = {
            block.column_offset.data_ptr<int32_t>(),
            block.row_indices.data_ptr<int32_t>(),
            block.forward_weights.data_ptr<float>(),
            block.row_offset.data_ptr<int32_t>(),
            block.column_indices.data_ptr<int32_t>(),
            block.backward_weights.data_ptr<float>(), 0};
      }

    for (int64_t dst = 0; dst < graph->vertices; ++dst) {
      const auto destination = vertex_group[dst];
      const auto destination_row = dst - offsets_[groups_[destination].first];
      const auto dst_degree = full_rep_graph->column_offset[dst + 1] -
                              full_rep_graph->column_offset[dst];
      for (int64_t edge = full_rep_graph->column_offset[dst];
           edge < full_rep_graph->column_offset[dst + 1]; ++edge) {
        const auto src = full_rep_graph->row_indices[edge];
        const auto source = vertex_group[src];
        const auto source_row = checked_index(
            src - offsets_[groups_[source].first]);
        auto &pair = pointers[destination][source];
        const auto slot = pair.cursor++;
        pair.rows[slot] = source == destination ? source_row :
            boundary_lookup[source][source_row];
        TORCH_CHECK(pair.rows[slot] >= 0,
                    "Cross-group source is missing from the boundary index");
        const auto src_degree = full_rep_graph->column_offset[src + 1] -
                                full_rep_graph->column_offset[src];
        pair.weights[slot] = 1.0f / std::sqrt(double(dst_degree) * src_degree);
        ++pair.csc[destination_row + 1];
        ++pair.csr[source_row + 1];
      }
    }
    for (size_t destination = 0; destination < groups_.size(); ++destination)
      for (auto &pair : blocks[destination]) {
        const auto source = pair.source;
        auto &data = pointers[destination][source];
        TORCH_CHECK(data.cursor == pair.edges,
                    "Fusion pair count changed during topology construction");
        for (int64_t row = 1; row <= groups_[destination].vertices; ++row)
          data.csc[row] += data.csc[row - 1];
        for (int64_t row = 1; row <= groups_[source].vertices; ++row)
          data.csr[row] += data.csr[row - 1];
        TORCH_CHECK(data.csc[groups_[destination].vertices] == pair.edges &&
                    data.csr[groups_[source].vertices] == pair.edges,
                    "Fusion CSC/CSR edge totals disagree");
        // Forward CSC addresses compact boundary rows; backward CSR keeps the
        // full source domain so OGA writes source gradients contiguously.
        std::vector<int32_t> cursor(data.csr,
                                    data.csr + groups_[source].vertices);
        for (int32_t dst = 0; dst < groups_[destination].vertices; ++dst)
          for (int32_t edge = data.csc[dst]; edge < data.csc[dst + 1]; ++edge) {
            const auto source_row = source == destination ? data.rows[edge] :
                boundary_rows[source][data.rows[edge]];
            const auto slot = cursor[source_row]++;
            data.columns[slot] = dst;
            data.reverse_weights[slot] = data.weights[edge];
          }
        for (int64_t row = 0; row < groups_[source].vertices; ++row)
          TORCH_CHECK(cursor[row] == data.csr[row + 1],
                      "Fusion CSR does not match forward CSC at source ", row);
      }
    if (gat_mode_) {
      auto attention_topology = prepare_attention_topology(blocks, boundary_rows);
      train_gat_groups(blocks, boundary_indices, attention_topology);
      return;
    }
    auto feature = torch::from_blob(gnndatum->local_feature,
        {static_cast<int64_t>(graph->vertices), input_dim_}, torch::kFloat32);
    auto labels = torch::from_blob(gnndatum->local_label,
        {static_cast<int64_t>(graph->vertices)}, torch::kInt64);
    auto masks = torch::from_blob(gnndatum->local_mask,
        {static_cast<int64_t>(graph->vertices)}, torch::kInt32);
    int64_t train_total = masks.eq(0).sum().item<int64_t>();
    TORCH_CHECK(train_total > 0, "MF requires training vertices");
    std::mt19937 shuffle(0);
    std::vector<size_t> order(groups_.size());
    std::iota(order.begin(), order.end(), 0);
    using DeviceSlices = std::vector<torch::Tensor>;
    auto transform_group = [&](size_t group_index) {
      torch::NoGradGuard no_grad;
      const auto &group = groups_[group_index];
      const auto first = offsets_[group.first];
      std::vector<DeviceSlices> output(t_devices_);
      std::vector<std::future<DeviceSlices>> workers;
      for (int t = 0; t < t_devices_; ++t) {
        const int64_t row_begin = group.vertices * t / t_devices_;
        const int64_t row_end = group.vertices * (t + 1) / t_devices_;
        if (row_begin == row_end) continue;
        workers.emplace_back(std::async(std::launch::async,
            [&, t, row_begin, row_end, first]() {
              torch::NoGradGuard no_grad_worker;
              c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, t));
              auto transformed = upload_features(
                  feature, first + row_begin, row_end - row_begin, t);
              for (size_t layer = 0; layer + 1 < P.size(); ++layer)
                transformed = torch::relu(transformed.mm(
                    P[layer]->W.to(torch::Device(torch::kCUDA, t))));
              DeviceSlices slices;
              for (int p = 0; p < p_devices_; ++p) {
                const int64_t begin = output_dim_ * p / p_devices_;
                const int64_t width = output_dim_ * (p + 1) / p_devices_ - begin;
                auto weight = P.back()->W.narrow(1, begin, width)
                    .to(torch::Device(torch::kCUDA, t));
                slices.push_back(torch::relu(transformed.mm(weight)));
              }
              return slices;
            }));
      }
      int worker = 0;
      for (int t = 0; t < t_devices_; ++t) {
        const int64_t row_begin = group.vertices * t / t_devices_;
        const int64_t row_end = group.vertices * (t + 1) / t_devices_;
        if (row_begin == row_end) continue;
        output[t] = workers[worker++].get();
      }
      return output;
    };
    for (int epoch = 0; epoch < iterations; ++epoch) {
      std::shuffle(order.begin(), order.end(), shuffle);
      std::vector<size_t> rank(groups_.size());
      for (size_t step = 0; step < order.size(); ++step) rank[order[step]] = step;
      std::vector<std::vector<DeviceSlices>> cache(
          groups_.size(), std::vector<DeviceSlices>(K, DeviceSlices(p_devices_)));
      std::vector<std::vector<DeviceSlices>> gpu_boundary_cache(
          groups_.size(), std::vector<DeviceSlices>(K, DeviceSlices(p_devices_)));
      std::vector<size_t> gpu_boundary_bytes(p_devices_, 0);
      std::vector<int64_t> gpu_cache_hits(p_devices_, 0);
      const size_t gpu_boundary_budget = memory_budget_ / 8;
      std::vector<std::vector<DeviceSlices>> gradients(
          groups_.size(), std::vector<DeviceSlices>(K + 1, DeviceSlices(p_devices_)));
      for (auto *parameter : P) parameter->zero_grad();
      double correct[3] = {0, 0, 0};
      double counts[3] = {0, 0, 0};
      int64_t reused_edges = 0;
      auto start = std::chrono::steady_clock::now();
      auto pending_t = std::async(std::launch::async, transform_group,
                                  order.front());
      for (size_t step = 0; step < order.size(); ++step) {
        const auto group_index = order[step];
        const auto &group = groups_[group_index];
        auto first = offsets_[group.first];
        torch::Tensor logits;
        {
          torch::NoGradGuard no_grad;
          auto transformed_slices = pending_t.get();
          if (step + 1 < order.size())
            pending_t = std::async(std::launch::async, transform_group,
                                    order[step + 1]);

          std::vector<std::vector<GraphChunkSparseBlock>> forward_topology(
              p_devices_, std::vector<GraphChunkSparseBlock>(blocks[group_index].size()));
          for (int layer = 1; layer <= K; ++layer) {
            std::vector<std::future<torch::Tensor>> workers;
            for (int p = 0; p < p_devices_; ++p) {
              const int device = t_devices_ + p;
              const int64_t width = output_dim_ * (p + 1) / p_devices_ -
                                    output_dim_ * p / p_devices_;
              workers.emplace_back(std::async(std::launch::async,
                  [&, device, p, width, layer, group_index]() {
                    torch::NoGradGuard no_grad_worker;
                    c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
                    auto output = torch::zeros(
                        {group.vertices, width},
                        torch::TensorOptions().dtype(torch::kFloat32)
                            .device(torch::Device(torch::kCUDA, device)));
                    torch::Tensor own_input;
                    if (layer == 1) {
                      own_input = torch::empty({group.vertices, width},
                          torch::TensorOptions().dtype(torch::kFloat32)
                              .device(torch::Device(torch::kCUDA, device)));
                      for (int t = 0; t < t_devices_; ++t) {
                        const int64_t row_begin = group.vertices * t / t_devices_;
                        const int64_t row_end = group.vertices * (t + 1) / t_devices_;
                        if (row_begin == row_end) continue;
                        own_input.narrow(0, row_begin, row_end - row_begin)
                            .copy_(transformed_slices[t][p]);
                      }
                    } else {
                      own_input = cache[group_index][layer - 1][p]
                          .to(torch::Device(torch::kCUDA, device));
                    }
                    if (layer == 1)
                      for (size_t block = 0; block < blocks[group_index].size(); ++block)
                        if (rank[blocks[group_index][block].source] <= rank[group_index])
                          forward_topology[p][block] = blocks[group_index][block]
                              .topology.forward_to(torch::Device(torch::kCUDA, device));
                    auto retain_boundary = [&](int cache_layer,
                                               const torch::Tensor &values) {
                      const auto rows = boundary_rows[group_index].size();
                      const size_t bytes = rows * width * sizeof(float);
                      if (!rows || bytes > gpu_boundary_budget -
                                             gpu_boundary_bytes[p]) return;
                      size_t free_bytes, total_bytes;
                      CHECK_CUDA_RESULT(cudaMemGetInfo(&free_bytes, &total_bytes));
                      if (free_bytes <= bytes + gpu_boundary_budget) return;
                      auto indices = boundary_indices[group_index]
                          .to(torch::Device(torch::kCUDA, device));
                      gpu_boundary_cache[group_index][cache_layer][p] =
                          values.index_select(0, indices);
                      gpu_boundary_bytes[p] += bytes;
                    };
                    if (layer == 1) {
                      retain_boundary(0, own_input);
                      auto indices = boundary_indices[group_index]
                          .to(torch::Device(torch::kCUDA, device));
                      cache[group_index][0][p] =
                          own_input.index_select(0, indices).cpu();
                    }
                    for (size_t block = 0; block < blocks[group_index].size(); ++block) {
                      const auto &pair = blocks[group_index][block];
                      if (rank[pair.source] > rank[group_index]) continue;
                      const auto &local = forward_topology[p][block];
                      torch::Tensor input;
                      if (pair.source == group_index) {
                        input = own_input;
                      } else if (gpu_boundary_cache[pair.source][layer - 1][p].defined()) {
                        input = gpu_boundary_cache[pair.source][layer - 1][p];
                        ++gpu_cache_hits[p];
                      } else {
                        input = cache[pair.source][layer - 1][p]
                            .to(torch::Device(torch::kCUDA, device));
                      }
                      output.add_(GraphChunk::spmm_csc(input, local.column_offset,
                          local.row_indices, local.forward_weights));
                    }
                    if (layer < K) retain_boundary(layer, output);
                    return output.to(torch::Device(torch::kCUDA, 0));
                  }));
            }
            std::vector<torch::Tensor> pieces;
            for (auto &worker : workers) pieces.push_back(worker.get());
            if (layer == 1) transformed_slices.clear();
            logits = torch::cat(pieces, 1);
            if (layer < K)
              for (int device = 0; device < p_devices_; ++device)
                cache[group_index][layer][device] = pieces[device].cpu();
            if (layer > 1)
              for (int p = 0; p < p_devices_; ++p)
                cache[group_index][layer - 1][p] =
                    cache[group_index][layer - 1][p]
                        .index_select(0, boundary_indices[group_index]);
          }
        }
        for (const auto &pair : blocks[group_index])
          if (pair.source != group_index && rank[pair.source] < rank[group_index])
            reused_edges += pair.edges;
        auto group_labels = labels.narrow(0, first, group.vertices).to(
            torch::Device(torch::kCUDA, 0));
        auto group_masks = masks.narrow(0, first, group.vertices).to(
            torch::Device(torch::kCUDA, 0));
        for (int split = 0; split < 3; ++split) {
          auto selected = group_masks.eq(split).nonzero().view({-1});
          counts[split] += selected.numel();
          if (selected.numel())
            correct[split] += logits.index_select(0, selected).argmax(1)
                .eq(group_labels.index_select(0, selected)).sum().item<int64_t>();
        }
        auto selected = group_masks.eq(0).nonzero().view({-1});
        if (selected.numel()) {
          auto leaf = logits.detach().set_requires_grad(true);
          auto loss = torch::nll_loss(leaf.index_select(0, selected).log_softmax(1),
                                      group_labels.index_select(0, selected), {},
                                      torch::Reduction::Sum) / train_total;
          loss.backward();
          auto loss_gradient = leaf.grad();
          for (int device = 0; device < p_devices_; ++device) {
            const int64_t begin = output_dim_ * device / p_devices_;
            const int64_t width = output_dim_ * (device + 1) / p_devices_ - begin;
            gradients[group_index][K][device] =
                loss_gradient.narrow(1, begin, width).contiguous().cpu();
          }
        }
      }
      gpu_boundary_cache.clear();
      cache.clear();

      for (auto step = order.rbegin(); step != order.rend(); ++step) {
        const auto group_index = *step;
        const auto &group = groups_[group_index];
        std::vector<std::vector<GraphChunkSparseBlock>> backward_topology(
            p_devices_, std::vector<GraphChunkSparseBlock>(blocks[group_index].size()));
        for (int layer = K; layer > 0; --layer) {
          if (!gradients[group_index][layer][0].defined()) continue;
          for (int p = 0; p < p_devices_; ++p) {
            const int device = t_devices_ + p;
            const int64_t width = output_dim_ * (p + 1) / p_devices_ -
                                  output_dim_ * p / p_devices_;
            c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
            auto upstream = gradients[group_index][layer][p]
                .to(torch::Device(torch::kCUDA, device));
            for (size_t block = 0; block < blocks[group_index].size(); ++block) {
              const auto &pair = blocks[group_index][block];
              if (rank[pair.source] > rank[group_index]) continue;
              auto &local = backward_topology[p][block];
              if (!local.row_offset.defined())
                local = pair.topology.backward_to(torch::Device(torch::kCUDA, device));
              auto contribution = GraphChunk::spmm_csr(
                  upstream, local.row_offset, local.column_indices,
                  local.backward_weights).cpu();
              auto &target = gradients[pair.source][layer - 1][p];
              if (!target.defined())
                target = torch::zeros({groups_[pair.source].vertices, width},
                                      torch::kFloat32);
              target.add_(contribution);
            }
          }
        }
        if (gradients[group_index][0][0].defined()) {
          for (int t = 0; t < t_devices_; ++t) {
            const int64_t row_begin = group.vertices * t / t_devices_;
            const int64_t row_end = group.vertices * (t + 1) / t_devices_;
            if (row_begin == row_end) continue;
            c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, t));
            auto encoded = upload_features(feature,
                offsets_[group.first] + row_begin, row_end - row_begin, t);
            for (auto *parameter : P)
              encoded = torch::relu(encoded.mm(
                  parameter->W.to(torch::Device(torch::kCUDA, t))));
            std::vector<torch::Tensor> encoded_grads;
            for (const auto &slice : gradients[group_index][0])
              encoded_grads.push_back(
                  slice.narrow(0, row_begin, row_end - row_begin)
                      .to(torch::Device(torch::kCUDA, t)));
            encoded.backward(torch::cat(encoded_grads, 1));
          }
        }
      }
      for (auto *parameter : P) {
        TORCH_CHECK(parameter->W.grad().defined(), "MF parameter gradient missing");
        parameter->reset_gradient(parameter->W.grad());
        parameter->learnG_with_decay_Adam();
        parameter->next();
      }
      for (int device = 0; device < num_devices; ++device) {
        c10::cuda::CUDAGuard guard(device);
        CHECK_CUDA_RESULT(cudaDeviceSynchronize());
      }
      double seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count();
      std::cout << "GNNmini::Running.MF.Epoch[" << epoch << "]:Times["
                << seconds << "(s)] train=" << correct[0] / counts[0]
                << " val=" << (counts[1] ? correct[1] / counts[1] : 0)
                << " test=" << (counts[2] ? correct[2] / counts[2] : 0)
                << " reused_edges=" << reused_edges
                << " gpu_cache_hits=" <<
                    std::accumulate(gpu_cache_hits.begin(), gpu_cache_hits.end(), int64_t(0))
                << std::endl;
    }
  }

public:
  GCN_TP_TD_pipeline_mf_impl(Graph<Empty> *input_graph, int epochs,
                             bool gat_mode = false)
      : graph(input_graph), iterations(epochs),
        num_devices(input_graph->config->gpu_num),
        num_pipelines(input_graph->config->pipeline_num),
        K(input_graph->config->K), gat_mode_(gat_mode) {
    if (num_devices == -1) CHECK_CUDA_RESULT(cudaGetDeviceCount(&num_devices));
    graph->init_gnnctx(graph->config->layer_string);
    graph->init_rtminfo();
  }

  void init_graph() {
    full_rep_graph = new FullyRepGraph(graph);
    full_rep_graph->GenerateAll();
    full_rep_graph->SyncAndLog("read_finish");
  }

  void init_nn() {
    TORCH_CHECK(full_rep_graph, "MF graph must be initialized before features");
    TORCH_CHECK(torch::cuda::is_available(), "MF requires CUDA");
    gnndatum = new GNNDatum(graph->gnnctx, graph);
    if (graph->config->feature_file == "random") {
      generate_random_data();
    } else {
      gnndatum->readFeature_Label_Mask(graph->config->feature_file,
                                      graph->config->label_file,
                                      graph->config->mask_file);
    }
    const auto &layers = graph->gnnctx->layer_size;
    TORCH_CHECK(layers.size() >= 2 &&
                K == static_cast<int>(layers.size()) - 1,
                "MF GCN requires one P propagation per T layer: K must equal "
                "the number of layer transitions in LAYERS");
    for (size_t i = 0; i + 1 < layers.size(); ++i) {
      auto *parameter = new Parameter(layers[i], layers[i + 1],
          graph->config->learn_rate, 0.9, 0.999, 1e-9,
          graph->config->weight_decay);
      parameter->init_parameter();
      parameter->set_decay(graph->config->decay_rate, graph->config->decay_epoch);
      parameter->to(torch::Device(torch::kCUDA, 0));
      parameter->Adam_to_GPU();
      P.push_back(parameter);
    }
    if (gat_mode_) {
      auto make_attention = [&]() {
        auto *parameter = new Parameter(layers.back(), K,
            graph->config->learn_rate, 0.9, 0.999, 1e-9,
            graph->config->weight_decay);
        parameter->init_parameter();
        parameter->set_decay(graph->config->decay_rate,
                             graph->config->decay_epoch);
        parameter->to(torch::Device(torch::kCUDA, 0));
        parameter->Adam_to_GPU();
        return parameter;
      };
      attention_source_ = make_attention();
      attention_destination_ = make_attention();
    }
  }

  void run() {
    TORCH_CHECK(graph->partitions == 1 && graph->config->with_cuda,
                "MF requires one MPI rank and PROC_CUDA:1");
    TORCH_CHECK(num_pipelines > 0 && iterations > 0 && num_devices >= 3 && K > 0 &&
                static_cast<int>(P.size()) == K,
                "MF requires EPOCHS and PIPELINENUM > 0, GPUNUM >= 3, "
                "and K equal to the number of NN layers");
    input_dim_ = graph->gnnctx->layer_size.front();
    output_dim_ = graph->gnnctx->layer_size.back();
    TORCH_CHECK(graph->vertices > 0 && output_dim_ > 0,
                "MF needs vertices and output features");
    size_t least_free = std::numeric_limits<size_t>::max();
    for (int device = 0; device < num_devices; ++device) {
      c10::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, device));
      size_t free_bytes, total_bytes;
      CHECK_CUDA_RESULT(cudaMemGetInfo(&free_bytes, &total_bytes));
      least_free = std::min(least_free, free_bytes);
    }
    memory_budget_ = least_free * 8 / 10;
    choose_task_devices();
    if (const char *limit = std::getenv("NTS_MF_GPU_BUDGET_MB")) {
      size_t parsed = 0;
      const auto mib = std::stoull(limit, &parsed);
      TORCH_CHECK(parsed == std::string(limit).size() && mib > 0 &&
                  mib <= std::numeric_limits<size_t>::max() / (1024 * 1024),
                  "NTS_MF_GPU_BUDGET_MB must be a positive integer");
      memory_budget_ = std::min(memory_budget_,
                                static_cast<size_t>(mib) * 1024 * 1024);
    }
    read_partitions();
    choose_groups();
    train_groups();
  }
};
