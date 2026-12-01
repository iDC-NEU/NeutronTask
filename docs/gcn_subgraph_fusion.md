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
Autograd sends feature gradients back through the P GPUs. Each epoch shuffles
the fixed fused-group order.

Preprocessing uses dynamic programming to select the highest-scoring grouping
of contiguous input partitions that fits the estimated memory budget. It uses
Eq. (4)'s boundary-embedding savings with `L` equal to the GNN layer count and
`|d|` equal to the mean layer input dimension, then subtracts replicated
topology bytes. With fixed T/P GPU counts, the inter-GPU tensor volume is the
same for every grouping and does not affect the choice. The memory check uses
80% of the least free GPU memory and includes CSC/CSR topology plus estimated
T/P activations; it is a conservative estimate, not an allocator guarantee.
The `MFFusion` log lists the selected groups and estimated savings relative to
the original partitioning.
Topology is built once directly into pinned CPU tensors before the timed
training epochs. Each P GPU uploads the CSC and CSR tensors asynchronously
from that storage, without an intermediate host-side topology copy. Feature
uploads register only the current group's original host-memory range and copy
it directly to GPU 0; if CUDA cannot register that range, the transfer uses a
regular host-to-device copy without allocating another host tensor.

Like the current `GCNTPTDpipeline` baseline, each fused group uses only edges
whose endpoints are both in that group. An edge between two original partitions
becomes available when those partitions are fused; edges between fused groups
remain excluded. This entry does not implement the paper's cross-group cached
neighbor reuse. Its `MF.Epoch` time covers
feature/topology uploads, forward, backward, optimizer, and synchronization,
but excludes graph construction and fusion selection. Compare model outputs
and timing only against a baseline with the same propagation graph and timer.
