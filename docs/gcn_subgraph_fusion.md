# GCN and GAT subgraph fusion

The `GCNTPTDpipelineMF` and `GATTPTDpipelineMF` entries implement the
paper's subgraph fusion mechanisms. The corresponding points are:

| Paper mechanism | Code |
| --- | --- |
| Section IV-B: reuse already computed neighbor embeddings and skip unavailable neighbors | `train_groups` uses the epoch's group rank and compact boundary caches. |
| Section V-A: memory-constrained fusion with a fixed grouping and shuffled epoch order | `choose_groups` scores all grouping subsets for up to four original partitions, also for five to eight partitions when the vertex/subset work budget allows, and uses contiguous-group dynamic programming otherwise; `train_groups` shuffles the selected groups each epoch. |
| Section V-B: zero-copy input streaming and dimension-aligned T/P communication | `upload_features`, `GraphChunkSparseBlock::forward_to`/`backward_to`, and direct T-GPU to P-GPU feature-slice copies. |
| Section V-C: outgoing-neighbor gradient aggregation | Pair blocks build source-grouped CSR; reverse propagation uses `GraphChunk::spmm_csr`. |
| Sections VI-A and VI-B: T/P decoupling, T recomputation, and GPU allocation | `train_groups` runs T before P and recomputes T in reverse; `choose_task_devices` measures a graph sample to assign T and P GPUs. |
| Section VI-A: GAT edge transformation before propagation | `train_gat_groups` projects source and destination scores on T GPUs before P GPUs gather edge scores, normalize them, and propagate messages. |

For up to four original partitions, and for five to eight partitions when
`vertices * 2^partitions <= 50 million`, the fusion search evaluates every
feasible set partition under the existing Eq. (4) score and memory estimate. When a
selected group combines nonadjacent partitions, preprocessing permutes the
CPU graph, features, labels, and masks so the existing contiguous GPU layout
can process it. Cases outside this search budget use contiguous-group dynamic
programming, which is not a global optimum over every grouping in Eq. (4).
The `GATTPTDpipelineMF` entry uses the same fusion planner, T/P GPU layout,
shuffled group order, and boundary caches with single-head additive attention.
T computes all vertex transformations and then the source and destination
attention projections for each P layer. P combines those projected scores
over every available incoming edge of a destination group, applies one
per-destination CSC softmax, and propagates with the resulting edge weights.
The current group's projected score rows move directly from T GPUs to each
P GPU; only compact boundary source scores are copied to the CPU for later
groups.
Edges from groups not yet processed in the epoch have zero attention. The
backward pass recomputes each group's P inputs, uses source-grouped CSR for
feature gradients, and sends score gradients back through the T projections.
`GraphChunkEdgeSoftmax` and `GraphChunkAttentionPropagation` implement the
two differentiable graph operations; `prepare_attention_topology` maps CSC
edges into CSR order and compact cross-group source rows. Dynamic attention
SpMM and edge-weight gradients use bounded-memory CUDA kernels rather than
materializing an edge-by-feature matrix. `choose_task_devices` includes the
attention work in its T/P timing sample.

The GAT entry is a task-decoupled GAT variant: attention for each P layer is
computed from the final T representation, rather than from an interleaved
GAT layer's intermediate representation. The existing
`GAT_Double_Decouple_pipeline` path uses a different execution path and is
not this fused trainer. The fused GAT code compiles, but GPU training and
paper accuracy/timing results have not been verified in this workspace.

For a short GAT configuration, use
`configs/gat_tp_td_pipeline_mf_cora_smoke.cfg` with one MPI rank. It uses
the existing two-partition Cora reorder and is not a four-partition paper
reproduction. The paper-width Cora, Reddit, and ogbn-products GAT configs
use the same data sources and widths as their GCN counterparts.

`GCNTPTDpipelineMF` is the training entry in
`toolkits/GCN_TP_TD_pipeline_mf.hpp`. For example:

```sh
OMP_NUM_THREADS=4 mpiexec -np 1 ./build/nts \
  configs/gcn_tp_td_pipeline_mf_products_4gpu.cfg
```

For a short three-GPU check, use
`configs/gcn_tp_td_pipeline_mf_cora_smoke.cfg` instead. Set `NTS_MF_T_GPUS=2`
with `configs/gcn_tp_td_pipeline_mf_cora_4gpu_smoke.cfg` to check the
two-T/two-P path.

The `*_h256_{2l,4l,8l}_4gpu.cfg` files for reddit and ogbn-products use the
paper's 256-wide hidden layers, 2/4/8 GCN layers, four original partitions,
and the local reordered datasets. They run 100 epochs for the paper's
epoch-to-accuracy protocol; verify dataset preprocessing and measured results
before treating them as a reproduction. The
older `gcn_tp_td_pipeline_mf_products_4gpu.cfg` uses a 64-wide hidden layer.
The existing reordered Cora dataset on `/home/hdd` has two original
partitions, so the older Cora configs are smoke tests. The checked-in
`nts_data/reorder/cora-4part` directory has four-partition topology but no
aligned feature, label, or mask files. Replaying the repository's METIS
partitioner with its supported weight dimensions does not reproduce that
topology; do not combine it with the raw Cora feature files. Generate a new,
aligned four-partition dataset before using the Cora `*_h128_{2l,4l,8l}_4gpu`
configs:

```sh
python3 toolkits/prepare_cora_mf.py \
  --generate-dir nts_data/reorder/cora-mf-4part
```

This needs NumPy and the METIS library used by the build. The generator uses
the four-constraint partitioning weights in `core/metis.hpp`, adds one self
loop per vertex, and verifies every remapped edge before writing the features,
labels, and masks. Generated data is local and can be recreated from the
tracked raw Cora files. The Cora configs use four original partitions, hidden
width 128, and 2/4/8 GCN layers as in Section VII-A. These configs also run
100 epochs; the separate Cora smoke configs remain short checks. This
GCN path does not apply dropout; the configs set `DROP_RATE:0.0` accordingly.

For attribute-free graphs, `FEATURE_FILE:random` generates reproducible
uniform FP32 features and class labels in vertex ID order. Masks use the
paper's 25% train, 50% validation, and 25% test split. This MF-specific path
does not require label or mask input files.

The input graph and feature, label, and mask files must use the same reordered
vertex IDs. `<edge-directory>/split_edge/partition.info` supplies the original
contiguous partitions; `PIPELINENUM` must equal its record count. At least
three visible GPUs are required. A pre-training sample uses the original
graph's first destination vertices and their real incoming edges and weights;
source IDs are mapped into the sampled embedding range for timing. It measures
T forward, recomputation, and backward time and P CSC/CSR propagation time.
Their ratio selects the T/P GPU counts using Eqs. (12)-(13), rounded to whole
devices and clamped to leave at least one GPU per task and one output feature
per P GPU.
Set `NTS_MF_T_GPUS` to a positive integer to override this count for a fixed
layout. The first T GPUs run on disjoint vertex rows of each fused group; the
remaining GPUs each propagate a disjoint output-feature slice. T weights are
copied from GPU 0, where their gradients and optimizer state are accumulated.
The logits are gathered on GPU 0
for the loss. The `MFSchedule` log records the sample and selected counts.
Each epoch shuffles the fixed fused-group order. For each group, propagation
uses its own edges and incoming edges from groups already computed in that
epoch; edges from groups not yet computed are skipped. The T GPUs transform
the next group while the P GPUs propagate the current group. The next group's T
result stays on the T GPUs until its P step begins, so T and P work
on separate GPU sets with one group of lookahead. `K` must match the number
of T layer transitions in `LAYERS`. Intermediate P outputs are cached on the
CPU as contiguous feature slices aligned with each P GPU.
Each P GPU also retains compact embeddings for vertices with outgoing edges to
other groups while its cache budget and free-memory reserve allow. Cross-group
forward blocks index these compact boundary rows; if a GPU entry is absent,
only those rows are uploaded from the CPU cache. Self-group blocks still use
the full local slice. The epoch log reports `gpu_cache_hits` for cross-group
block uses served by the GPU cache. A group's full CPU layer output is reduced
to its boundary rows as soon as the next P layer has consumed it; CPU and GPU
boundary caches are released before the backward pass.
The backward pass visits groups in
reverse order, uses source-grouped CSR to accumulate gradients along the same
active edges, then recomputes the group's T layers to update their parameters.
The epoch log reports how many cross-group edges reused cached embeddings.

Preprocessing scores feasible groupings with the estimated memory budget. For
up to four original partitions, and five to eight when the vertex/subset work
budget permits, it searches all set partitions; otherwise it uses dynamic
programming over contiguous groups. It uses
Eq. (4)'s boundary-embedding savings with `L` equal to the GNN layer count and
`|d|` equal to the mean layer input dimension, then subtracts replicated
topology bytes. A cross-group edge is active when its source group runs first;
the score counts half of such edges in expectation over shuffled orders.
The memory check uses 80% of the least free GPU memory and includes all
incoming CSC/CSR edges, boundary inputs, and all T-layer recomputation
activations plus estimated P states; it is
a conservative estimate, not an allocator guarantee.
Set `NTS_MF_GPU_BUDGET_MB` to a positive MiB value to cap this estimate for
memory-constrained runs. For example, `NTS_MF_T_GPUS=1` and a 12 MiB cap with
the three-GPU Cora configuration keep its two original partitions separate and
exercise cross-group caching.
The `MFFusion` log lists the selected groups and estimated savings relative to
the original partitioning.
Topology is built once directly into pinned CPU tensors before the timed
training epochs. Preprocessing counts group-pair edges in one graph pass and
fills their CSC arrays in a second pass; it then derives source-grouped CSR
from those arrays. Each P GPU uploads the active CSC blocks once per group's
forward pass and the active CSR blocks once per group's backward pass, reusing
them across layers. The asynchronous copies read pinned storage directly,
without an intermediate host-side topology copy. Feature
uploads register only the current T GPU's vertex-row range and copy it
directly to that GPU; if CUDA cannot register that range, the transfer uses a
regular host-to-device copy without allocating another host tensor.
Each T GPU's last layer computes the P GPUs' output-feature slices directly,
avoiding a full output matrix and a separate column-packing step. The T GPU
row slices are copied directly into the corresponding P GPU's feature slice;
only compact boundary rows are copied to the CPU for cross-group reuse. The reverse
pass recomputes T on the same vertex rows and accumulates weight gradients
onto GPU 0.

An edge between original partitions becomes an internal edge when those
partitions are fused. Other cross-group edges are used when their source group
has already executed in the current epoch. The forward CSC uses compact
boundary-row indices for cross-group edges, while the source-grouped CSR keeps
the full source domain for backward gradient aggregation. During forward, the
CPU cache retains `K` compact boundary layers for completed groups and one full
layer for the current group. Backward gradients use the same per-GPU
feature-slice layout. Its `MF.Epoch` time covers
feature/topology uploads, forward, backward, optimizer, and synchronization,
but excludes graph construction and fusion selection. Compare model outputs
and timing only against a baseline with the same propagation graph and timer.
