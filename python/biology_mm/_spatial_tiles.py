"""Compact candidate tiles for orthorhombic periodic short-range kernels."""

from itertools import product

import numpy as np


_TILE_WIDTH = 32
_BATCH_SIZE = 262_144
_MAX_AXIS_CELLS = (1 << 21) - 1  # Three cell coordinates fit a signed int64 key.
_MAX_INDEX = np.iinfo(np.int32).max


def _cell_keys(positions, box, counts):
    widths = box / counts
    keys = np.empty(len(positions), dtype=np.int64)
    for first in range(0, len(positions), _BATCH_SIZE):
        section = slice(first, first + _BATCH_SIZE)
        coordinates = positions[section]
        if not np.isfinite(coordinates).all():
            raise ValueError("positions must be finite")
        wrapped = np.remainder(coordinates, box)
        wrapped /= widths
        cells = wrapped.astype(np.int64)
        np.minimum(cells, counts - 1, out=cells)
        keys[section] = (cells[:, 0] * counts[1] + cells[:, 1]) * counts[2] + cells[:, 2]
    return keys


def _array_offsets(lengths):
    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    return offsets


def _neighbors(occupied, counts):
    """Yield aligned cell IDs for each non-self periodic stencil offset."""
    xy, z = np.divmod(occupied, counts[2])
    x, y = np.divmod(xy, counts[1])
    cell_ids = np.arange(len(occupied))
    # Offsets -1 and +1 alias on an axis with two cells. With one cell,
    # both aliases are the center. Visit each wrapped offset only once.
    axis_offsets = [(0,) if n == 1 else (0, 1) if n == 2 else (-1, 0, 1) for n in counts]
    for dx, dy, dz in product(*axis_offsets):
        if dx == dy == dz == 0:
            continue
        neighbor = (
            ((x + dx) % counts[0] * counts[1] + (y + dy) % counts[1]) * counts[2]
            + (z + dz) % counts[2]
        )
        higher = neighbor > occupied
        target_keys = neighbor[higher]
        target_ids = np.searchsorted(occupied, target_keys)
        np.minimum(target_ids, len(occupied) - 1, out=target_ids)
        present = occupied[target_ids] == target_keys
        yield cell_ids[higher][present], target_ids[present]


def _emit_pairs(out_i, out_j, cursor, tile_offsets, src, dst):
    """Expand triangular blocks or rectangles without unbounded scratch arrays."""
    src_starts = tile_offsets[src]
    src_width = tile_offsets[src + 1] - src_starts
    if dst is None:
        pair_offsets = _array_offsets(src_width * (src_width + 1) // 2)
    else:
        dst_starts = tile_offsets[dst]
        dst_width = tile_offsets[dst + 1] - dst_starts
        pair_offsets = _array_offsets(src_width * dst_width)

    for first in range(0, int(pair_offsets[-1]), _BATCH_SIZE):
        last = min(first + _BATCH_SIZE, int(pair_offsets[-1]))
        batch_indexes = np.arange(first, last, dtype=np.int64)
        blocks = np.searchsorted(pair_offsets[1:], batch_indexes, side="right")
        if dst is None:
            # Counting backwards turns the last row into a triangle of size 1,
            # the last two rows into one of size 3, and so on.
            reverse = pair_offsets[blocks + 1] - 1 - batch_indexes
            rows_from_end = ((np.sqrt(8 * reverse + 1) - 1) * 0.5).astype(np.int64)
            row = src_width[blocks] - 1 - rows_from_end
            column = (
                src_width[blocks] - 1 - reverse + rows_from_end * (rows_from_end + 1) // 2
            )
            j = src_starts[blocks] + column
        else:
            row, column = np.divmod(batch_indexes - pair_offsets[blocks], dst_width[blocks])
            j = dst_starts[blocks] + column
        output = slice(cursor + first, cursor + last)
        out_i[output] = src_starts[blocks] + row + 1
        out_j[output] = j + 1
    return cursor + int(pair_offsets[-1])


def build_orthorhombic_tiles(positions, box_lengths, search_radius):
    """Return order, inclusive tile starts/ends, and unique candidate tile pairs.

    All five arrays are contiguous one-based int32 arrays. The order maps a
    tile's atom slots to input atom indices. Tiles have at most 32 atoms from
    one occupied cell. The radius includes any neighbor skin and candidate pairs
    include all minimum-image pairs within that radius. Kernels still need to
    apply their own minimum-image displacement, exclusions and exact cutoff.

    Storage follows occupied cells and their local tile pairs. A cell with an
    arbitrarily large atom count can still require quadratic candidate storage.
    """
    positions = np.asarray(positions)
    box = np.asarray(box_lengths, dtype=np.float64)
    radius = float(search_radius)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.dtype.kind not in "fiu":
        raise ValueError("positions must be a real array with shape (N, 3)")
    if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
        raise ValueError("box_lengths must contain three positive finite lengths")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("search_radius must be positive and finite")
    if len(positions) > _MAX_INDEX:
        raise OverflowError("atom count exceeds the int32 tile index limit")
    if len(positions) == 0:
        return tuple(np.empty(0, dtype=np.int32) for _ in range(5))

    with np.errstate(over="ignore"):
        # Nudge exact division boundaries towards coarser cells to preserve
        # coverage at the radius despite floating-point binning near a seam.
        counts = np.nextafter(box / radius, 0)
    counts = counts.clip(1, _MAX_AXIS_CELLS).astype(np.int64)
    keys = _cell_keys(positions, box, counts)
    permutation = np.argsort(keys, kind="stable")
    sorted_keys = keys[permutation]
    order = permutation.astype(np.int32)
    order += 1
    del keys, permutation

    cell_edges = np.concatenate(([0], np.flatnonzero(np.diff(sorted_keys)) + 1, [len(order)]))
    occupied = sorted_keys[cell_edges[:-1]]
    del sorted_keys
    cell_atoms = np.diff(cell_edges)
    cell_tiles = (cell_atoms + _TILE_WIDTH - 1) // _TILE_WIDTH
    tile_offsets = _array_offsets(cell_tiles)

    start_bases = np.repeat(cell_edges[:-1] - tile_offsets[:-1] * _TILE_WIDTH, cell_tiles)
    first_atoms = start_bases + np.arange(tile_offsets[-1]) * _TILE_WIDTH
    tile_starts = (first_atoms + 1).astype(np.int32)
    tile_ends = np.minimum(first_atoms + _TILE_WIDTH, np.repeat(cell_edges[1:], cell_tiles))
    tile_ends = tile_ends.astype(np.int32)
    del first_atoms, start_bases

    pair_count = int(np.sum(cell_tiles * (cell_tiles + 1) // 2))
    for src, dst in _neighbors(occupied, counts):
        pair_count += int(np.sum(cell_tiles[src] * cell_tiles[dst]))
    if pair_count > _MAX_INDEX:
        raise OverflowError("candidate pair count exceeds the int32 tile index limit")

    tile_i = np.empty(pair_count, dtype=np.int32)
    tile_j = np.empty(pair_count, dtype=np.int32)
    cursor = _emit_pairs(tile_i, tile_j, 0, tile_offsets, np.arange(len(occupied)), None)
    for src, dst in _neighbors(occupied, counts):
        cursor = _emit_pairs(tile_i, tile_j, cursor, tile_offsets, src, dst)
    return order, tile_starts, tile_ends, tile_i, tile_j
