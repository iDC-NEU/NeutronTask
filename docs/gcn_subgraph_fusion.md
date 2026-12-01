# GCN subgraph fusion

`GCNTPTDpipelineMF` is the training entry in
`toolkits/GCN_TP_TD_pipeline_mf.hpp`. For example:

```sh
OMP_NUM_THREADS=4 mpiexec -np 1 ./build/nts \
  configs/gcn_tp_td_pipeline_mf_products_4gpu.cfg
```

For a short three-GPU check, use
`configs/gcn_tp_td_pipeline_mf_cora_smoke.cfg` instead.

The input graph and feature, label, and mask files must use the same reordered
vertex IDs. `<edge-directory>/split_edge/partition.info` supplies the original
contiguous partitions; `PIPELINENUM` must equal its record count. At least
three visible GPUs are required. GPU 0 runs the T layers and optimizer; GPUs
1 through `GPUNUM-1` each hold the fused group's topology and propagate a
disjoint output-feature slice. The logits are gathered on GPU 0 for the loss.
Each epoch shuffles the fixed fused-group order. For each group, propagation
uses its own edges and incoming edges from groups already computed in that
epoch; edges from groups not yet computed are skipped. Intermediate P outputs
are cached on the CPU as contiguous feature slices aligned with each P GPU.
The backward pass visits groups in
reverse order, uses source-grouped CSR to accumulate gradients along the same
active edges, then recomputes the group's T layers to update their parameters.
The epoch log reports how many cross-group edges reused cached embeddings.

Preprocessing uses dynamic programming to select the highest-scoring grouping
of contiguous input partitions that fits the estimated memory budget. It uses
Eq. (4)'s boundary-embedding savings with `L` equal to the GNN layer count and
`|d|` equal to the mean layer input dimension, then subtracts replicated
topology bytes. A cross-group edge is active when its source group runs first;
the score counts half of such edges in expectation over shuffled orders.
The memory check uses 80% of the least free GPU memory and includes all
incoming CSC/CSR edges, boundary inputs, and estimated T/P activations; it is
a conservative estimate, not an allocator guarantee.
The `MFFusion` log lists the selected groups and estimated savings relative to
the original partitioning.
Topology is built once directly into pinned CPU tensors before the timed
training epochs. Each P GPU uploads the CSC and CSR tensors asynchronously
from that storage, without an intermediate host-side topology copy. Feature
uploads register only the current group's original host-memory range and copy
it directly to GPU 0; if CUDA cannot register that range, the transfer uses a
regular host-to-device copy without allocating another host tensor.
The last T layer computes each P GPU's output-feature slice directly into a
contiguous matrix, avoiding a full output matrix and a separate column-packing
step before the CPU cache.

An edge between original partitions becomes an internal edge when those
partitions are fused. Other cross-group edges are used when their source group
has already executed in the current epoch. Cached embeddings currently live
in CPU memory and are uploaded again when needed; retaining the boundary cache
on each P GPU remains future work. The CPU cache holds the T output and up to
`K - 1` P outputs for all vertices until the epoch's reverse pass, so it needs
CPU memory proportional to `K * |V| * output_dimension`; backward gradients
use the same per-GPU slice layout. Its `MF.Epoch` time covers
feature/topology uploads, forward, backward, optimizer, and synchronization,
but excludes graph construction and fusion selection. Compare model outputs
and timing only against a baseline with the same propagation graph and timer.
