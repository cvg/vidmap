"""Frontend random draws that do not depend on the process-wide generators."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vidmap.frontend.models.depth.da3_inference import Da3Inference
from vidmap.frontend.tracking.nms import prop_tracker_nms
from vidmap.frontend.tracking.salient_keypoint_selection import SalientKeypointSelector
from vidmap.utils.seeding import seeded_torch_rng

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")),
]


def _sample(device, seed):
    scores = torch.rand((1, 48, 64), generator=torch.Generator().manual_seed(3)).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    return prop_tracker_nms(scores, 2, num_corresp=100, generator=generator).cpu()


@pytest.mark.parametrize("device", DEVICES)
def test_keypoint_sampling_depends_only_on_its_generator(device):
    torch.manual_seed(0)
    first = _sample(device, 7)
    torch.manual_seed(12345)
    torch.rand(1000, device=device)
    assert len(first) > 0
    assert torch.equal(first, _sample(device, 7))
    # A different seed draws different samples, so the generator is really used.
    assert not torch.equal(first, _sample(device, 8))


@pytest.mark.parametrize("device", DEVICES)
def test_seeded_torch_rng_is_repeatable_and_restores_global_state(device):
    torch.manual_seed(99)
    expected_after = torch.rand(4, device=device)
    torch.manual_seed(99)
    with seeded_torch_rng(4, "a.jpg", device=device):
        inside_a = torch.randperm(1000, device=device)
    after = torch.rand(4, device=device)
    with seeded_torch_rng(4, "a.jpg", device=device):
        inside_a_again = torch.randperm(1000, device=device)
    with seeded_torch_rng(4, "b.jpg", device=device):
        inside_b = torch.randperm(1000, device=device)
    assert torch.equal(after, expected_after)
    assert torch.equal(inside_a, inside_a_again)
    assert not torch.equal(inside_a, inside_b)


def _selector(seed):
    options = SimpleNamespace(
        max_kps=200,
        salient_density_ref_kps=2000,
        salient_density_std=0.1,
        salient_density_power=1.0,
        salient_density_max_scale=3.0,
        nms_radius=3,
    )
    return SalientKeypointSelector(options, generator=torch.Generator().manual_seed(seed))


def _select(selector):
    candidates = np.random.default_rng(0).uniform(0, 63, size=(400, 2))
    available = np.ones(len(candidates), dtype=bool)
    return selector.select(candidates, available, available, None, occupied_count=0, current_size=(64, 48))


def test_salient_selector_consumes_one_stream_across_keyframes():
    selector, twin = _selector(5), _selector(5)
    first, second = _select(selector), _select(selector)
    assert first.any()
    # The stream continues: identical inputs on the next keyframe give a new selection.
    assert not np.array_equal(first, second)
    # A selector seeded the same way repeats the whole sequence.
    assert np.array_equal(first, _select(twin))
    assert np.array_equal(second, _select(twin))


def _noisy(output):
    # Stands in for DA3's post-processing, which draws from the global torch generator.
    return {"depth": output["depth"] + torch.rand(output["depth"].shape)}


def _da3_postprocess(names, index):
    branch = SimpleNamespace(_process_mono_sky_estimation=_noisy)
    model = SimpleNamespace(
        da3=branch,
        da3_metric=branch,
        _apply_metric_scaling=lambda output, metric: output,
        _apply_depth_alignment=lambda output, metric: output,
        _handle_sky_regions=lambda output, metric: output,
    )
    stub = SimpleNamespace(model=model, _window=lambda outputs, i: {"depth": outputs["depth"][i : i + 1]})
    batch = {"depth": torch.zeros(len(names), 4)}
    return Da3Inference._postprocess_window(stub, batch, batch, index, names[index], device="cpu")["depth"]


def test_da3_postprocessing_depends_only_on_the_frame_name():
    torch.manual_seed(0)
    in_batch = _da3_postprocess(["a.jpg", "b.jpg"], 1)
    torch.manual_seed(12345)
    alone = _da3_postprocess(["b.jpg"], 0)
    assert torch.equal(in_batch, alone)
    assert not torch.equal(alone, _da3_postprocess(["a.jpg"], 0))
