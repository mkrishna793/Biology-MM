"""Bounded batches of unique candidate pairs from a periodic linked-cell stencil."""

from itertools import product

import numpy as np


_PAIR_BATCH_SIZE = 32768


def _cell_pair_batches(order, starts, sizes, src, dst, *, same_cell):
    """Expand cell rectangles in chunks without storing all atom pairs."""
    populations = sizes[src] * sizes[dst]
    ends = np.cumsum(populations)
    if not len(ends):
        return
    offsets = ends - populations
    for begin in range(0, int(ends[-1]), _PAIR_BATCH_SIZE):
        flat = np.arange(begin, min(begin + _PAIR_BATCH_SIZE, ends[-1]))
        block = np.searchsorted(ends, flat, side="right")
        local_i, local_j = np.divmod(flat - offsets[block], sizes[dst[block]])
        if same_cell:
            # Exclude self and reverse pairs in each square diagonal block.
            keep = local_i < local_j
            block, local_i, local_j = block[keep], local_i[keep], local_j[keep]
        if block.size:
            yield order[starts[src[block]] + local_i], order[starts[dst[block]] + local_j]


def periodic_pair_batches(positions, inverse_box, cutoff):
    """Yield candidate index arrays using fractional MIC and O(N) cell storage.

    Each axis with multiple cells has perpendicular cell width at least the
    cutoff. For a fractional minimum-image displacement within cutoff, its
    endpoints are therefore in the same or adjacent cells on every axis.
    A crowded cell may still entail quadratic work, at bounded scratch cost.
    """
    if len(positions) < 2:
        return
    widths = 1.0 / np.linalg.norm(inverse_box, axis=1)
    # Limit only key bit width. Reducing the count preserves stencil coverage.
    counts = np.clip(np.floor(widths / cutoff), 1, 1 << 20).astype(np.int64)
    nx, ny, nz = counts
    frac = positions @ inverse_box.T
    frac -= np.floor(frac)
    cell = np.minimum((frac * counts).astype(np.int64), counts - 1)
    keys = cell[:, 0] + nx * (cell[:, 1] + ny * cell[:, 2])
    del frac, cell
    order = np.argsort(keys)
    occupied, starts, sizes = np.unique(keys[order], return_index=True, return_counts=True)
    del keys

    multiple = np.flatnonzero(sizes > 1)
    yield from _cell_pair_batches(order, starts, sizes, multiple, multiple, same_cell=True)

    x = occupied % nx
    y = (occupied // nx) % ny
    z = occupied // (nx * ny)
    # When the grid is one or two cells wide, distinct stencil offsets can
    # alias. Modulo the offset first, then remove reverse orientations.
    offsets = sorted({(dx % nx, dy % ny, dz % nz)
                      for dx, dy, dz in product((-1, 0, 1), repeat=3)})
    for dx, dy, dz in offsets:
        offset = (dx, dy, dz)
        inverse = (-dx % nx, -dy % ny, -dz % nz)
        if offset == (0, 0, 0) or offset > inverse:
            continue
        neighbor = (x + dx) % nx + nx * ((y + dy) % ny + ny * ((z + dz) % nz))
        dst = np.searchsorted(occupied, neighbor)
        src = np.flatnonzero(dst < len(occupied))
        if offset == inverse:
            src = src[src < dst[src]]
        src = src[occupied[dst[src]] == neighbor[src]]
        yield from _cell_pair_batches(order, starts, sizes, src, dst[src], same_cell=False)
