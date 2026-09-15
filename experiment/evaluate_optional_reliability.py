"""Evaluate the optional STRIDE evidence-to-output consistency check."""

from __future__ import annotations

import argparse
import glob
import os

from evaluate_all import GT_DIR, evaluate_scene


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene",
        action="append",
        help="Evaluate one scene. Repeat the option for multiple scenes.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate every scene with available ground truth.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse completed STRIDE_EOC evaluations.",
    )
    args = parser.parse_args()

    if args.all:
        scenes = sorted(
            os.path.splitext(os.path.basename(path))[0]
            for path in glob.glob(os.path.join(GT_DIR, "*.json"))
        )
    elif args.scene:
        scenes = args.scene
    else:
        parser.error("Use --all or provide at least one --scene.")

    for scene in scenes:
        evaluate_scene(
            scene,
            ["STRIDE_EOC"],
            skip_existing=args.skip_existing,
        )


if __name__ == "__main__":
    main()
