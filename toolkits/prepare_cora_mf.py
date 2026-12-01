"""Prepare aligned Cora data for four-partition MF experiments.

The existing partitioner uses METIS recursive partitioning with four vertex
weights: train, evaluation, test, and in-degree.  It then orders vertices by
partition and by original ID within each partition.  The checked-in four-part
edge file may come from a different preprocessing run; verification mode does
not write data unless its full edge set matches the reconstructed permutation.
Generation mode writes a new, internally aligned dataset from the raw files.
"""

import argparse
import ctypes
from collections import Counter
from pathlib import Path

import numpy as np


def read_edges(path, vertices):
    data = np.fromfile(path, dtype="<u4")
    if data.size % 2:
        raise ValueError(f"Invalid edge file: {path}")
    edges = data.reshape(-1, 2)
    if edges.size and np.max(edges) >= vertices:
        raise ValueError(f"Edge endpoint exceeds vertex count: {path}")
    return edges


def read_rows(path, vertices):
    rows = Path(path).read_bytes().splitlines(keepends=True)
    if len(rows) != vertices:
        raise ValueError(f"Expected {vertices} rows in {path}, got {len(rows)}")
    for index, row in enumerate(rows):
        fields = row.split(maxsplit=1)
        if len(fields) != 2 or int(fields[0]) != index:
            raise ValueError(f"Invalid row ID at line {index + 1} in {path}")
    return rows


def partition(raw_edges, masks, vertices, parts, library, dimensions):
    # FullyRepGraph builds a destination-indexed CSC from the raw edge order.
    destinations = raw_edges[:, 1].astype(np.int64)
    counts = np.bincount(destinations, minlength=vertices)
    xadj = np.empty(vertices + 1, dtype=np.int64)
    xadj[0] = 0
    np.cumsum(counts, out=xadj[1:])
    adjncy = raw_edges[np.argsort(destinations, kind="stable"), 0].astype(np.int64)
    weights = np.zeros((vertices, dimensions), dtype=np.int64)
    names = {b"train": 0, b"eval": 1, b"val": 1, b"test": 2}
    for vertex, row in enumerate(masks):
        name = row.split()[1]
        if name in names and names[name] < dimensions and (dimensions != 2 or name == b"train"):
            weights[vertex, names[name]] = 1
    if dimensions == 2:
        weights[:, 1] = counts
    elif dimensions == 4:
        weights[:, 3] = counts

    metis = ctypes.CDLL(str(library))
    index = ctypes.c_int64
    pointer = ctypes.POINTER(index)
    metis.METIS_PartGraphRecursive.argtypes = [pointer] * 13
    metis.METIS_PartGraphRecursive.restype = ctypes.c_int
    n = index(vertices)
    constraints = index(dimensions)
    nparts = index(parts)
    objective = index()
    membership = np.empty(vertices, dtype=np.int64)
    result = metis.METIS_PartGraphRecursive(
        ctypes.byref(n), ctypes.byref(constraints), xadj.ctypes.data_as(pointer),
        adjncy.ctypes.data_as(pointer), weights.ctypes.data_as(pointer),
        None, None, ctypes.byref(nparts), None, None, None,
        ctypes.byref(objective), membership.ctypes.data_as(pointer))
    if result != 1 or np.any((membership < 0) | (membership >= parts)):
        raise RuntimeError(f"METIS partition failed with status {result}")
    return membership


def verified_order(raw_edges, reordered_edges, membership, expected_sizes):
    order = np.argsort(membership, kind="stable")
    sizes = np.bincount(membership, minlength=len(expected_sizes))
    if not np.array_equal(sizes, expected_sizes):
        raise ValueError(f"Partition sizes differ: {sizes.tolist()} != {expected_sizes.tolist()}")
    old_to_new = np.empty(len(order), dtype=np.uint32)
    old_to_new[order] = np.arange(len(order), dtype=np.uint32)
    transformed = old_to_new[raw_edges]
    loops = np.arange(len(order), dtype=np.uint32)
    transformed = np.concatenate((transformed, np.column_stack((loops, loops))))
    edge_dtype = np.dtype([("src", "<u4"), ("dst", "<u4")])
    actual = np.sort(reordered_edges.view(edge_dtype).reshape(-1), order=("src", "dst"))
    expected = np.sort(transformed.view(edge_dtype).reshape(-1), order=("src", "dst"))
    if not np.array_equal(actual, expected):
        raise ValueError("Reconstructed vertex IDs do not match the reordered edge file")
    return order


def structural_colors(raw_edges, reordered_edges, vertices, expected_sizes):
    """Refine degree colors jointly to measure graph-mapping ambiguity."""
    graphs = []
    for edges in (raw_edges, reordered_edges):
        neighbors = [[] for _ in range(vertices)]
        for src, dst in edges:
            if src != dst:
                neighbors[int(dst)].append(int(src))
        graphs.append(neighbors)
    colors = [[len(neighbors) for neighbors in graph] for graph in graphs]
    for iteration in range(vertices):
        signatures = [[(colors[side][vertex],
                        tuple(sorted(colors[side][neighbor] for neighbor in graph[vertex])))
                       for vertex in range(vertices)]
                      for side, graph in enumerate(graphs)]
        palette = {signature: color for color, signature in enumerate(
            sorted(set(signatures[0]) | set(signatures[1])))}
        refined = [[palette[signature] for signature in side] for side in signatures]
        if Counter(refined[0]) != Counter(refined[1]):
            raise ValueError("Raw and reordered graphs have different structure")
        if refined == colors:
            break
        colors = refined
    sizes = Counter(colors[0])
    ambiguous = sum(size for size in sizes.values() if size > 1)
    boundaries = np.cumsum(expected_sizes)
    by_color = {}
    for new_id, color in enumerate(colors[1]):
        by_color.setdefault(color, set()).add(int(np.searchsorted(boundaries, new_id, side="right")))
    mixed = sum(sizes[color] for color, parts in by_color.items()
                if sizes[color] > 1 and len(parts) > 1)
    print(f"Structural refinement: {len(sizes)} classes, "
          f"{ambiguous} ambiguous vertices, {mixed} across partitions "
          f"after {iteration + 1} iterations")
    return colors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("nts_data"))
    parser.add_argument("--reordered-dir", type=Path,
                        default=Path("nts_data/reorder/cora-4part"))
    parser.add_argument("--metis-library", type=Path,
                        default=Path("/home/fuzb/lib/metis/lib/libmetis.so"))
    parser.add_argument("--generate-dir", type=Path,
                        help="Generate a fresh, aligned four-partition dataset here")
    args = parser.parse_args()
    vertices = 2708
    feature = read_rows(args.raw_dir / "cora.featuretable", vertices)
    label = read_rows(args.raw_dir / "cora.labeltable", vertices)
    mask = read_rows(args.raw_dir / "cora.mask", vertices)
    raw_edges = read_edges(args.raw_dir / "cora.2708.edge", vertices)
    if args.generate_dir:
        if args.generate_dir.exists() and any(args.generate_dir.iterdir()):
            raise ValueError(f"Generation directory must be empty: {args.generate_dir}")
        membership = partition(raw_edges, mask, vertices, 4, args.metis_library, 4)
        sizes = np.bincount(membership, minlength=4)
        order = np.argsort(membership, kind="stable")
        old_to_new = np.empty(vertices, dtype=np.uint32)
        old_to_new[order] = np.arange(vertices, dtype=np.uint32)
        loops = np.arange(vertices, dtype=np.uint32)
        edges = np.concatenate((old_to_new[raw_edges], np.column_stack((loops, loops))))
        verified_order(raw_edges, edges, membership, sizes)
        output_dir = args.generate_dir
        (output_dir / "split_edge").mkdir(parents=True, exist_ok=True)
        edges.astype("<u4", copy=False).tofile(output_dir / "reorder.edge.self")
        with (output_dir / "split_edge/partition.info").open("w") as stream:
            for part, size in enumerate(sizes):
                stream.write(f"{part} {size}\n")
        print(f"Generated {len(edges)} edges with partition sizes {sizes.tolist()}")
    else:
        partition_file = args.reordered_dir / "split_edge/partition.info"
        info = np.loadtxt(partition_file, dtype=np.int64, ndmin=2)
        if (info.shape != (4, 2) or not np.array_equal(info[:, 0], np.arange(4))
                or np.any(info[:, 1] <= 0) or int(info[:, 1].sum()) != vertices):
            raise ValueError("Expected four positive, numbered Cora partitions")
        output_dir = args.reordered_dir
        reordered_edges = read_edges(output_dir / "reorder.edge.self", vertices)
        order = None
        for dimensions in range(1, 5):
            membership = partition(raw_edges, mask, vertices, 4,
                                   args.metis_library, dimensions)
            try:
                order = verified_order(raw_edges, reordered_edges, membership, info[:, 1])
            except ValueError as error:
                print(f"METIS dimensions={dimensions}: {error}")
            else:
                print(f"Matched METIS dimensions={dimensions}")
                break
        if order is None:
            structural_colors(raw_edges, reordered_edges, vertices, info[:, 1])
            raise ValueError("No supported METIS partition reproduces the checked-in graph")

    for name, rows in (("featuretable", feature), ("labeltable", label), ("mask", mask)):
        output = output_dir / f"reorder.{name}"
        with output.open("wb") as stream:
            for new_id, old_id in enumerate(order):
                stream.write(str(new_id).encode() + b" " + rows[int(old_id)].split(maxsplit=1)[1])
        print(f"Wrote {output}")
    print(f"Verified all {len(raw_edges) + vertices} reordered edge records")


if __name__ == "__main__":
    main()
