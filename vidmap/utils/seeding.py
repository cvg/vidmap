"""Seeded random generators for repeatable runs.

Random draws must not depend on the process-wide numpy or torch generators:
those are seeded from OS entropy at startup, and any other consumer (a library,
a background thread, a new call site) shifts every later draw. Two patterns
replace them:

- Sequential work in a fixed order (the tracking loop, bundle adjustment) owns
  one generator per sampling site, seeded once from the site key and consumed
  in order.
- Work that runs on threads or resumes from a partial cache (relative-pose
  pairs, per-image depth) seeds each item from the site key plus the item's own
  key, so an item's draws do not depend on scheduling or on what was cached.

COLMAP's API takes a seed per estimation, not a generator; ``next_colmap_seed``
draws those seeds from a site's generator.
"""

import contextlib
import zlib
from collections.abc import Iterator

import numpy as np
import torch

# One fixed key per sampling site, so two sites never draw the same stream.
# Changing a value changes every draw at that site.
TRACK_NMS_SAMPLING = 1
TRACK_DENSITY_THINNING = 2
TRACK_TVG_RANSAC = 3
DEPTH_POSTPROCESSING = 4
TRACK_SALIENT_SAMPLING = 5
MAPPER_PAIR_RANSAC = 6
BA_TRIANGULATION = 7

# COLMAP estimators that run once per reconstruction, or whose one options object
# covers all items (verify_matches), get this fixed seed. COLMAP reseeds RANSAC at
# every estimation when given a seed >= 0.
COLMAP_FIXED_SEED = 0


def _seed_bits(keys: tuple[int, ...], bits: int) -> int:
    state = np.random.SeedSequence(keys).generate_state(1, dtype=np.uint64)[0]
    return int(state) >> (64 - bits)


def torch_generator(site: int, *, device: torch.device | str) -> torch.Generator:
    """Return a torch generator on ``device`` for one sampling site."""
    # Keep the seed within the non-negative int64 range that torch accepts.
    return torch.Generator(device=device).manual_seed(_seed_bits((site,), 63))


def numpy_generator(site: int) -> np.random.Generator:
    """Return a numpy generator for one sampling site."""
    return np.random.default_rng(site)


def colmap_seed(site: int, key: int) -> int:
    """Return a COLMAP seed for one site and work item (a non-negative int32, as pycolmap requires)."""
    return _seed_bits((site, key), 31)


def next_colmap_seed(rng: np.random.Generator) -> int:
    """Draw the next COLMAP seed (a non-negative int32, as pycolmap requires) from a site's generator."""
    return int(rng.integers(0, 2**31))


@contextlib.contextmanager
def seeded_torch_rng(site: int, image_name: str, *, device: torch.device | str) -> Iterator[None]:
    """Seed the global torch generators for third-party code that draws from them.

    The seed comes from the site and the image name (CRC32, which unlike ``hash``
    is not salted per process). On exit, the CPU generator and the generator of
    ``device`` are restored, so code outside the block neither depends on nor
    shifts their draws. ``torch.manual_seed`` also reseeds the generators of
    other devices, which are not restored.
    """
    seed = _seed_bits((site, zlib.crc32(image_name.encode("utf-8"))), 63)
    device = torch.device(device)
    cuda_devices = [device] if device.type == "cuda" else []
    # fork_rng saves CPU and the listed CUDA devices, but manual_seed also resets MPS.
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            yield
    finally:
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
