from itertools import product

import numpy as np
import pytest


def build_tiles(positions, box, radius):
    from biology_mm._spatial_tiles import build_orthorhombic_tiles

    return build_orthorhombic_tiles(positions, box, radius)


def candidate_pairs(positions, box, radius):
    order, starts, ends, tile_i, tile_j = build_tiles(positions, box, radius)
    for array in (order, starts, ends, tile_i, tile_j):
        assert array.dtype == np.int32
        assert array.flags.c_contiguous
    np.testing.assert_array_equal(np.sort(order), np.arange(1, len(positions) + 1))
    np.testing.assert_array_equal(starts[1:], ends[:-1] + 1)
    assert starts[0] == 1 and ends[-1] == len(positions)
    assert np.all((starts <= ends) & (ends - starts < 32))
    assert np.all((0 < tile_i) & (tile_i <= tile_j) & (tile_j <= len(starts)))
    tile_pairs = list(zip(tile_i, tile_j))
    assert len(set(tile_pairs)) == len(tile_pairs)

    tiles = [order[first - 1:last] - 1 for first, last in zip(starts, ends)]
    result = set()
    for i, j in tile_pairs:
        for a, b in product(tiles[i - 1], tiles[j - 1]):
            if a == b or (i == j and a > b):
                continue
            pair = (min(a, b), max(a, b))
            assert pair not in result
            result.add(pair)
    return result


@pytest.mark.parametrize("box", [[0.3, 1.1, 2.3], [1.1, 1.1, 1.1], [2.3, 2.3, 2.3]])
def test_contains_all_minimum_image_pairs_without_wrapped_aliases(box):
    box = np.asarray(box)
    rng = np.random.default_rng(98)
    positions = (rng.random((90, 3)) + rng.integers(-3, 4, (90, 3))) * box
    positions[:2] = np.array([[0.01] * 3, [0.99] * 3]) * box
    radius = 0.46
    candidates = candidate_pairs(positions, box, radius)
    i, j = np.triu_indices(len(positions), 1)
    displacement = positions[i] - positions[j]
    displacement -= box * np.rint(displacement / box)
    within_radius = np.sum(displacement**2, axis=1) <= radius**2
    assert set(zip(i[within_radius], j[within_radius])) <= candidates
    assert (0, 1) in candidates


def test_multiple_blocks_in_each_periodic_neighbor_cell():
    positions = np.full((147, 3), 0.01)
    positions[71:, 0] = 3.99
    candidates = candidate_pairs(positions, [4.0, 4.0, 4.0], 0.6)
    assert len(candidates) == len(positions) * (len(positions) - 1) // 2


def test_distant_occupied_cells_do_not_emit_tile_pairs():
    positions = np.array(list(product([0.1, 4.1, 8.1], repeat=3)))
    order, _, _, tile_i, tile_j = build_tiles(positions, [12, 12, 12], 1.1)
    assert len(tile_i) == len(order)
    np.testing.assert_array_equal(tile_i, tile_j)


def test_empty_tiles_and_invalid_geometry():
    arrays = build_tiles(np.empty((0, 3)), [1, 1, 1], 0.2)
    assert len(arrays) == 5
    assert all(a.shape == (0,) and a.dtype == np.int32 for a in arrays)
    for positions, box, radius in (
        ([[np.inf, 0.1, 0.2]], [1, 1, 1], 0.2),
        ([[0.1, 0.1]], [1, 1, 1], 0.2),
        ([[0.1, 0.2, 0.3]], [0, 1, 1], 0.2),
        ([[0.1, 0.2, 0.3]], [1, 1, 1], np.nan),
        ([[0.1, 0.2, 0.3]], [1, 1, 1], 0.0),
    ):
        with pytest.raises(ValueError):
            build_tiles(positions, box, radius)
