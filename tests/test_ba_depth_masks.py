"""Tests for the depth-prior masks of bundle adjustment (vidmap.mapper.stages.bundle_adjustment.adjuster)."""

import logging
from types import SimpleNamespace

import numpy as np
import pycolmap

from vidmap.mapper.stages.bundle_adjustment.adjuster import BundleAdjuster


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
