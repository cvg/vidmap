"""Tests for the depth-prior masks of bundle adjustment (vidmap.mapper.stages.bundle_adjustment.adjuster)."""

import logging
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest

from vidmap.mapper.stages.bundle_adjustment.adjuster import (
    BundleAdjuster,
    depth_cutoff_keep_mask,
    gross_depth_outlier_keep_mask,
    median_log_depth_scale,
    whitened_log_depth_residuals,
)


def keep(depths, projected, stddevs, *, log_scale=0.0, threshold=2.0):
    return gross_depth_outlier_keep_mask(
        np.asarray(depths, dtype=float),
        np.asarray(projected, dtype=float),
        np.asarray(stddevs, dtype=float),
        log_scale=log_scale,
        threshold=threshold,
    )


def test_gate_rejects_a_bad_prior_when_prior_and_point_are_both_below_one_metre():
    # 0.5 m prior against a 0.9 m point: an 80% error. main clipped both logs to 1e-6, so this prior passed.
    assert keep([0.5], [0.9], [0.025]).tolist() == [False]


def test_gate_does_not_loosen_with_depth():
    # The same 20% log error, stddev 5% of depth. main rejected it at 2 m and kept it at 10 m, because it divided
    # a log residual by a stddev in metres. The gate depends only on stddev / depth, so it rejects both.
    d = np.array([2.0, 10.0])
    p = d * np.exp(0.2)
    s = 0.05 * d
    assert keep(d, p, s).tolist() == [False, False]


def test_gate_applies_the_image_scale():
    # The prior is 10% short of the point, and the image scale says exactly that: the scaled prior agrees.
    d = np.array([3.0])
    p = d * np.exp(0.1)
    s = 0.015 * d
    assert keep(d, p, s).tolist() == [False]
    assert keep(d, p, s, log_scale=0.1).tolist() == [True]


def test_gate_threshold_boundary():
    d = np.array([4.0, 4.0])
    s = 0.05 * d  # relative stddev 0.05, so the bound on the log residual is threshold * 0.05
    p = d * np.exp(np.array([0.099, 0.101]))
    assert keep(d, p, s).tolist() == [True, False]
    assert keep(d, p, s, threshold=3.0).tolist() == [True, True]


def test_gate_rejects_a_point_behind_the_camera():
    assert keep([2.0], [-1.0], [0.1]).tolist() == [False]


def test_gate_does_not_clip_tiny_or_negative_depths():
    # The depth cost sees log(10) here; clipping both to 1e-6 would make the residual zero.
    assert keep([1e-7], [1e-8], [5e-9]).tolist() == [False]
    assert keep([1e-7], [-1.0], [5e-9]).tolist() == [False]
    assert keep([0.0], [1.0], [0.05]).tolist() == [False]
    assert keep([np.nan], [1.0], [0.05]).tolist() == [False]


def cutoff(depths, projected, stddevs, *, log_scale=0.0, param_multiplier=1.0, depth_cutoff=2.0):
    return depth_cutoff_keep_mask(
        np.asarray(depths, dtype=float),
        np.asarray(projected, dtype=float),
        np.asarray(stddevs, dtype=float),
        log_scale=log_scale,
        param_multiplier=param_multiplier,
        depth_cutoff=depth_cutoff,
    )


def test_cutoff_with_zero_scale_matches_the_original_expression():
    rng = np.random.default_rng(2)
    d = rng.uniform(0.2, 20, 500)
    p = d * np.exp(rng.normal(0, 0.1, 500))
    s = 0.05 * d
    expected = np.abs(np.log(d.clip(1e-6, None)) - np.log(p.clip(1e-6, None))) < 2 * (0.5 * s / d.clip(1e-6, None))
    np.testing.assert_array_equal(cutoff(d, p, s, param_multiplier=0.5), expected)


def test_cutoff_applies_the_image_scale():
    # A 3 m prior, scale exp(0.1), 1.5 cm stddev. Unscaled it is cut; scaled it agrees.
    d, p, s = [3.0], [3.0 * np.exp(0.1)], [0.015]
    assert cutoff(d, p, s).tolist() == [False]
    assert cutoff(d, p, s, log_scale=0.1).tolist() == [True]


def test_truncation_residuals_with_zero_scale_match_the_original_expression():
    rng = np.random.default_rng(3)
    d = rng.uniform(-1, 20, 500)
    p = rng.uniform(-1, 20, 500)
    s = 0.05 * np.abs(d)
    mask = (d > 0) & (p > 0)
    expected = (np.log(d[mask]) - np.log(p[mask])) / np.clip(s[mask] / d[mask], 1e-6, None)
    np.testing.assert_array_equal(whitened_log_depth_residuals(d, p, s, log_scale=0.0), expected)


def test_truncation_residuals_apply_the_image_scale():
    # Every prior is 20% short of its point, and the image scale says exactly that: the scaled residuals vanish.
    d = np.array([1.0, 2.0, 5.0])
    p = d * np.exp(0.2)
    s = 0.05 * d
    np.testing.assert_allclose(whitened_log_depth_residuals(d, p, s, log_scale=0.0), -0.2 / 0.05)
    np.testing.assert_allclose(whitened_log_depth_residuals(d, p, s, log_scale=0.2), 0.0, atol=1e-12)


def test_depth_scale_with_all_points_in_front_matches_the_original_expression():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.5, 20, 301)
    d = p * np.exp(rng.normal(0.3, 0.1, 301))
    expected = float(np.median(np.log(p.clip(1e-6, None) / d.clip(1e-6, None))))
    assert median_log_depth_scale(p, d) == pytest.approx(expected, rel=1e-12)


def test_depth_scale_ignores_points_behind_the_camera():
    # Three of five points project behind the camera. main clipped them to 1e-6, and its median fell to about
    # log(1e-6 / 2). The estimate now uses the two points in front, whose scale is log(2).
    p = np.array([4.0, 4.0, -1.0, -2.0, -3.0])
    d = np.full(5, 2.0)
    assert median_log_depth_scale(p, d) == pytest.approx(np.log(2.0))
    # With no point in front, the estimate has nothing to go on.
    assert median_log_depth_scale(np.array([-1.0, -2.0, -3.0]), d[:3]) is None


class _Observations:
    def __init__(self):
        self.deleted, self.added = [], []

    def delete_point3D(self, point3D_id):
        self.deleted.append(point3D_id)

    def add_point3D(self, xyz, track):
        self.added.append((np.asarray(xyz), [(e.image_id, e.point2D_idx) for e in track.elements]))


def _fake_adjuster(depths, log_depth_scales):
    """One risky point seen by keypoint 0 of every image in `depths`; every camera sits at the origin and looks along
    +z, and the keypoint is the principal point, so a lift puts the point at (0, 0, depth * scale)."""
    image_ids = list(depths)
    track = SimpleNamespace(elements=[SimpleNamespace(image_id=i, point2D_idx=0) for i in image_ids])
    camera = SimpleNamespace(cam_from_img=lambda xy: np.zeros_like(xy, dtype=float))
    image = SimpleNamespace(
        cam_from_world=pycolmap.Rigid3d, camera=camera, point2D=lambda index: SimpleNamespace(xy=np.zeros(2))
    )
    images = {i: image for i in image_ids}
    reconstruction = SimpleNamespace(points3D={7: SimpleNamespace(track=track)}, images=images, image=images.get)
    image_data = {
        i: SimpleNamespace(depth_validity=[True], depth_values=[depth if depth is not None else 0.0])
        for i, depth in depths.items()
    }
    for i, depth in depths.items():
        if depth is None:
            image_data[i].depth_validity = [False]
    return SimpleNamespace(
        triangulator=SimpleNamespace(retriangulate=lambda options: "triangulator output"),
        reconstruction=reconstruction,
        options=SimpleNamespace(triangulation=SimpleNamespace(min_angle=0.0)),
        small_triangulation_angle_ids=lambda min_angle: np.array([7]),
        small_triangulation_angle_mask=lambda ids, small_ids: np.isin(ids, small_ids),
        observations=_Observations(),
        solve_state=SimpleNamespace(image_data=image_data.get),
        log_depth_scales=log_depth_scales,
    )


def test_retriangulate_lifts_from_the_first_image_with_a_positive_depth_and_a_scale():
    # Image 1 has a NaN depth, image 2 a zero depth, image 3 no scale estimate; image 4 can lift.
    adjuster = _fake_adjuster({1: np.nan, 2: 0.0, 3: 2.0, 4: 3.0}, {1: 0.0, 2: 0.0, 4: np.log(2.0)})
    assert BundleAdjuster.retriangulate(adjuster, None) == "triangulator output"
    assert adjuster.observations.deleted == [7]
    [(xyz, track)] = adjuster.observations.added
    np.testing.assert_allclose(xyz, [0.0, 0.0, 6.0])
    assert track == [(1, 0), (2, 0), (3, 0), (4, 0)]


def test_retriangulate_drops_a_risky_point_that_no_image_can_lift(caplog):
    adjuster = _fake_adjuster({1: None, 2: -1.0, 3: 2.0}, {1: 0.0, 2: 0.0})
    with caplog.at_level(logging.DEBUG, logger="vidmap.mapper.stages.bundle_adjustment.adjuster"):
        BundleAdjuster.retriangulate(adjuster, None)
    assert "Lifted 0 points, dropped 1 risky points" in caplog.text
    assert "Skipped 1 lifts from a depth that is not positive and 1 from images without a depth scale" in caplog.text
    assert adjuster.observations.deleted == [7]
    assert adjuster.observations.added == []


def _fake_scale_adjuster(z=None, previous=None):
    """By default, image 1 sees points 4 m in front with 2 m priors (scale 2), and image 2 sees points 1-3 m behind
    the camera. `z` maps image ids to the depths of their three points; `previous` sets log_depth_scales."""
    if z is None:
        z = {1: np.array([4.0, 4.0, 4.0]), 2: np.array([-1.0, -2.0, -3.0])}

    class _Pose:
        def __init__(self, image_id):
            self.image_id = image_id

        def __mul__(self, points):
            return np.column_stack([np.zeros((3, 2)), z[self.image_id]])

    images = {
        i: SimpleNamespace(cam_from_world=lambda i=i: _Pose(i), get_observation_point2D_idxs=lambda: [0, 1, 2])
        for i in z
    }
    image_data = {i: SimpleNamespace(depth_validity=[True] * 3, depth_values=[2.0] * 3) for i in z}
    adjuster = SimpleNamespace(
        point3D_table=lambda: SimpleNamespace(xyz=np.zeros((3, 3)), indices=lambda ids: np.arange(3)),
        reconstruction=SimpleNamespace(reg_image_ids=lambda: list(z), images=images),
        solve_state=SimpleNamespace(image_data=image_data.get),
        image_point3D_ids=lambda image: np.arange(3),
    )
    if previous is not None:
        adjuster.log_depth_scales = previous
    return adjuster


def test_an_image_with_every_point_behind_the_camera_takes_the_other_images_scale():
    # main's estimate collapsed towards log(1e-6 / d) for image 2.
    scales = BundleAdjuster.estimate_log_depth_scales(_fake_scale_adjuster())
    assert scales == pytest.approx({1: np.log(2.0), 2: np.log(2.0)})


def test_with_no_image_in_front_each_image_keeps_its_previous_scale_else_zero():
    behind = np.array([-1.0, -2.0, -3.0])
    adjuster = _fake_scale_adjuster({1: behind, 2: behind}, previous={1: 0.3})
    assert BundleAdjuster.estimate_log_depth_scales(adjuster) == pytest.approx({1: 0.3, 2: 0.0})
