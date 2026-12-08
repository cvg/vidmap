"""Evaluate a saved reconstruction or re-evaluate benchmark results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _evaluate_reconstruction(argv: list[str]) -> int:
    import pycolmap

    from vidmap.benchmark.trajectory import (
        AbsoluteTrajectoryEvaluator,
        AbsoluteTrajectoryOptions,
        convert_numpy_scalars_to_builtin,
    )
    from vidmap.datasets.base import CANONICAL_UNPOSED_IMAGES_FILENAME, image_has_public_pose
    from vidmap.utils.parsers import parse_image_list

    parser = argparse.ArgumentParser(description="Evaluate a saved reconstruction at an explicit set of GT frames.")
    parser.add_argument("--rec-dir", type=Path, required=True, help="Estimated COLMAP reconstruction.")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Reference COLMAP reconstruction.")
    parser.add_argument("--frames", type=Path, help="Image-name list (default: all cam0 frames in GT).")
    args = parser.parse_args(argv)

    ground_truth = pycolmap.Reconstruction(args.gt_dir)
    unposed = {img.name for img in ground_truth.images.values() if img.has_pose and not image_has_public_pose(img)}
    sidecar = args.gt_dir.resolve().parent / CANONICAL_UNPOSED_IMAGES_FILENAME
    if sidecar.is_file():
        unposed.update(json.loads(sidecar.read_text(encoding="utf-8"))["image_names"])
    for img in list(ground_truth.images.values()):
        if img.name in unposed and img.has_pose:
            ground_truth.deregister_frame(img.frame_id)

    estimated = pycolmap.Reconstruction(args.rec_dir)
    names = (
        parse_image_list(args.frames, quiet=True)
        if args.frames is not None
        else [img.name for img in ground_truth.images.values() if img.name.startswith("cam0/")]
    )
    evaluator = AbsoluteTrajectoryEvaluator(options=AbsoluteTrajectoryOptions(eval_on_full_gt_timeline=True))
    result = evaluator.evaluate(
        estimated_reconstruction=estimated,
        ground_truth_reconstruction=ground_truth,
        image_names=names,
    )
    summary = result.data["summary"]
    report = {
        "num_requested": len({name for name in names if name.startswith("cam0/")}),
        "num_gt_supported": len(summary["should_have_ids"]),
        "num_registered": len(summary["have_ids"]),
        "pose_auc": {f"{t:g}m": summary[f"AUC-ate@{t * 100}"] for t in evaluator.options.ate_thresholds},
        "ate": result.ate,
    }
    print(json.dumps(convert_numpy_scalars_to_builtin(report), indent=2))
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    flags = {arg.split("=", 1)[0] for arg in args}
    if flags & {"--rec-dir", "--gt-dir"}:
        return _evaluate_reconstruction(args)
    if "--frames" in flags:
        print("error: --frames requires --rec-dir and --gt-dir", file=sys.stderr)
        raise SystemExit(2)
    from vidmap.benchmark.report import main as evaluate_benchmark

    return evaluate_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
