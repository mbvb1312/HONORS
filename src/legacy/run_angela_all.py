"""
run_manipriya_all.py  --  Run MANIPRIYA on ALL DETRAC videos (stable + unstable)
and store results in PAPER/thirutu/<scene>/

No ground truth needed. Just runs the model and saves outputs so you can
create GT annotations afterwards.

USAGE:
    python run_angela_all.py              # run all 100 videos
    python run_angela_all.py --skip 40    # skip first 40 (resume)
    python run_angela_all.py --only MVI_39051 MVI_40201   # specific ones
"""

import cv2
import numpy as np
import json
import os
import sys
import glob
import tempfile
import traceback
import time
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DETRAC_ROOT = os.path.join(SCRIPT_DIR, "archive (1)", "DETRAC-Images", "DETRAC-Images")
OUTPUT_ROOT = os.path.join(SCRIPT_DIR, "thirutu")

sys.path.insert(0, SCRIPT_DIR)


def frames_to_video(frames_dir, output_path, fps=25.0):
    """Convert directory of img00001.jpg ... to a .mp4 video."""
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "img*.jpg")))
    if not frame_files:
        frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")))
    if not frame_files:
        raise FileNotFoundError(f"No images in {frames_dir}")

    sample = cv2.imread(frame_files[0])
    H, W = sample.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video writer: {output_path}")

    for fp in frame_files:
        frame = cv2.imread(fp)
        if frame is not None:
            writer.write(frame)
    writer.release()
    return output_path, len(frame_files)


def run_manipriya_on_scene(scene_name):
    """Run MANIPRIYA on one scene and save outputs to thirutu/<scene>/."""
    frames_dir = os.path.join(DETRAC_ROOT, scene_name)
    if not os.path.isdir(frames_dir):
        print(f"  [SKIP] No frames folder: {frames_dir}")
        return False

    output_dir = os.path.join(OUTPUT_ROOT, scene_name)

    # Skip if already processed (results.json exists)
    if os.path.exists(os.path.join(output_dir, "results.json")):
        print(f"  [SKIP] Already processed: {scene_name}")
        return True

    # Remove old ANGELA results if they exist
    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    # Convert frames to temp video
    tmp_video = os.path.join(tempfile.gettempdir(), f"{scene_name}_manipriya.mp4")
    try:
        print(f"  Converting frames to video...")
        _, n_frames = frames_to_video(frames_dir, tmp_video, fps=25.0)
        print(f"  {n_frames} frames converted")
    except Exception as e:
        print(f"  [ERROR] Frame conversion failed: {e}")
        return False

    # Run MANIPRIYA
    try:
        from MANIPRIYA import MANIPRIYADetector
        detector = MANIPRIYADetector(tmp_video)
        results = detector.process()
        detector.generate_outputs(output_dir, results)

        # Save a summary for quick reference
        summary = {
            "scene": scene_name,
            "architecture": "MANIPRIYA",
            "lane_count": results.get("lane_count", 0),
            "global_confidence": results.get("global_confidence", 0),
            "vmm_K": results.get("vmm_params", {}).get("K", 0),
            "lanes": []
        }
        for lane in results.get("lanes", []):
            summary["lanes"].append({
                "lane_id": lane.get("lane_id"),
                "direction_angle": lane.get("direction_angle"),
                "cardinal_direction": lane.get("cardinal_direction"),
                "coherence": lane.get("coherence"),
                "area_pixels": lane.get("area_pixels", 0),
            })

        with open(os.path.join(output_dir, "manipriya_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print(f"  Detected {results.get('lane_count', len(results.get('lanes', [])))} lane(s), "
              f"confidence={results.get('global_confidence', 0):.3f}")
        return True

    except Exception as e:
        print(f"  [ERROR] MANIPRIYA failed: {e}")
        traceback.print_exc()
        # Save error log
        with open(os.path.join(output_dir, "error.txt"), "w") as f:
            f.write(f"Scene: {scene_name}\nError: {str(e)}\n")
            traceback.print_exc(file=f)
        return False

    finally:
        # Clean up temp video
        if os.path.exists(tmp_video):
            try:
                os.remove(tmp_video)
            except:
                pass


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run MANIPRIYA on all DETRAC videos")
    parser.add_argument("--skip", type=int, default=0,
                        help="Skip first N scenes (for resuming)")
    parser.add_argument("--only", nargs="+", default=None,
                        help="Only process these specific scenes")
    args = parser.parse_args()

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # Get all scene folders
    if args.only:
        all_scenes = sorted(args.only)
    else:
        all_scenes = sorted([
            d for d in os.listdir(DETRAC_ROOT)
            if os.path.isdir(os.path.join(DETRAC_ROOT, d)) and d.startswith("MVI_")
        ])

    total = len(all_scenes)
    print("=" * 70)
    print(f"  MANIPRIYA (RD-Pro) Batch Runner  -  {total} videos")
    print(f"  Output: {OUTPUT_ROOT}")
    if args.skip:
        print(f"  Skipping first {args.skip}")
    print("=" * 70)

    success_count = 0
    fail_count = 0
    skip_count = 0

    for i, scene in enumerate(all_scenes):
        if i < args.skip:
            skip_count += 1
            continue

        print(f"\n[{i+1}/{total}] Processing {scene}...")
        t0 = time.time()

        ok = run_manipriya_on_scene(scene)
        elapsed = time.time() - t0

        if ok:
            success_count += 1
            print(f"  Done in {elapsed:.1f}s")
        else:
            fail_count += 1
            print(f"  FAILED after {elapsed:.1f}s")

    # Final summary
    print("\n" + "=" * 70)
    print(f"  BATCH COMPLETE")
    print(f"  Total:   {total}")
    print(f"  Success: {success_count}")
    print(f"  Failed:  {fail_count}")
    print(f"  Skipped: {skip_count}")
    print(f"  Results: {OUTPUT_ROOT}")
    print("=" * 70)

    # Write batch summary
    batch_summary = {
        "total_scenes": total,
        "architecture": "MANIPRIYA",
        "success": success_count,
        "failed": fail_count,
        "skipped": skip_count,
        "scenes_processed": [s for s in all_scenes[args.skip:]],
    }
    with open(os.path.join(OUTPUT_ROOT, "batch_summary.json"), "w") as f:
        json.dump(batch_summary, f, indent=2)


if __name__ == "__main__":
    main()
