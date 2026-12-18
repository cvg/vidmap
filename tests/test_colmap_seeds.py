"""Seeds passed to COLMAP estimators."""

import numpy as np
import pycolmap

from vidmap.utils.seeding import COLMAP_FIXED_SEED, colmap_seed, next_colmap_seed


def test_geometric_verification_ransac_is_seeded():
    from vidmap.frontend.options.preparation import GeomVerifOptions
    from vidmap.frontend.preparation.geometric_verification import _verification_options

    options = pycolmap.TwoViewGeometryOptions(_verification_options(GeomVerifOptions(), 0.8))
    assert options.ransac.random_seed == COLMAP_FIXED_SEED


def test_generated_seeds_are_accepted_by_pycolmap():
    # pycolmap seeds are int32, so every helper must stay below 2**31.
    rng = np.random.default_rng(0)
    seeds = [next_colmap_seed(rng) for _ in range(1000)] + [colmap_seed(6, key) for key in range(1000)]
    assert all(0 <= seed < 2**31 for seed in seeds)
    options = pycolmap.IncrementalTriangulatorOptions()
    options.random_seed = 2**31 - 1
    assert options.random_seed == 2**31 - 1
