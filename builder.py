#!/usr/bin/env python
"""
Build the struck-through inpainting dataset from a folder of manuscript PNGs.

    python build_dataset.py                          # /manuscripts -> data/
    python build_dataset.py --src /manuscripts --out data --variants 3
    python build_dataset.py --limit 3                # quick trial on 3 images

For every <name>.png it rotates the image, finds the text boxes (your
segmentation code), and calls generate_dataset, which writes

    data/<name>/clean/        256x256 clean window, one per box
    data/<name>/struck/       256x256 image with ONE box struck through
    data/<name>/masks/        256x256 binary mask (255 = inpaint)
    data/<name>/manifest.jsonl, config.json

and finally merges every per-image manifest into data/manifest.jsonl.
Images that already have a manifest are skipped (use --overwrite to redo them),
so an interrupted run can simply be started again.

Needs strikethrough.py and strikethrough_dataset.py next to this script.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import cv2

from generator import generate_dataset

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
# Merged over the defaults in strikethrough_dataset.DEFAULT_PARAMS
# (your tuned set, incl. color_scale=.6 and opacity=.99).
PARAMS = {}

# Optional per-variant randomisation, e.g.
#   {"thickness": (0.06, 0.12), "jaggedness": (0.05, 0.25)}
PARAM_RANGES = {}

# Segmentation (unchanged from your notebook)
MIN_STD = 8
MAX_STD = 20
MIN_HEIGHT = 70
MIN_WIDTH = 10

ROTATIONS = {
    "cw": cv2.ROTATE_90_CLOCKWISE,
    "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
    "none": None,
}


def segment_boxes(image):
    """Your text segmentation: returns [(x, y, w, h), ...] sorted top-to-bottom, left-to-right."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 30))
    merged = cv2.dilate(bw, kernel, iterations=1)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h <= MIN_HEIGHT or w <= MIN_WIDTH:
            continue
        _, stddev = cv2.meanStdDev(gray[y:y + h, x:x + w])
        if MAX_STD > stddev[0, 0] >= MIN_STD:
            boxes.append((int(x), int(y), int(w), int(h)))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="manuscripts", help="folder with the manuscript PNGs")
    ap.add_argument("--out", default="data", help="output root; one sub-folder per image")
    ap.add_argument("--variants", type=int, default=3, help="strike-throughs per box")
    ap.add_argument("--window", type=int, default=256, help="output image size")
    ap.add_argument("--rotate", choices=list(ROTATIONS), default="cw",
                    help="rotation applied to every image before segmentation (default: cw)")
    ap.add_argument("--seed", type=int, default=0, help="base seed (same seed -> same dataset)")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N images")
    ap.add_argument("--overwrite", action="store_true", help="redo images that already have a manifest")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() == ".png")
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"no .png files found in {src}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} images in {src} -> {out}/")

    done, skipped_existing, failed, no_boxes = 0, 0, [], []
    n_boxes = n_samples = n_box_skips = 0
    t0 = time.time()

    for i, f in enumerate(files, 1):
        tag = f"[{i}/{len(files)}] {f.name}"
        if (out / f.stem / "manifest.jsonl").exists() and not args.overwrite:
            skipped_existing += 1
            print(f"{tag}: already done, skipping")
            continue
        try:
            image = cv2.imread(str(f))
            if image is None:
                raise IOError("could not read image")
            if ROTATIONS[args.rotate] is not None:
                image = cv2.rotate(image, ROTATIONS[args.rotate])
            boxes = segment_boxes(image)
            if not boxes:
                no_boxes.append(f.name)
                print(f"{tag}: no boxes found, skipping")
                continue
            records = generate_dataset(
                image, boxes, f, out_root=out, n_variants=args.variants,
                params=PARAMS, param_ranges=PARAM_RANGES, window=args.window,
                base_seed=args.seed, verbose=False,
            )
            cfg = json.load(open(out / f.stem / "config.json"))
            n_box_skips += len(cfg["skipped"])
            n_boxes += len(boxes)
            n_samples += len(records)
            done += 1
            print(f"{tag}: {len(boxes)} boxes -> {len(records)} samples"
                  + (f" ({len(cfg['skipped'])} boxes too large, skipped)" if cfg["skipped"] else ""))
        except Exception as e:                              # keep going; report at the end
            failed.append((f.name, f"{type(e).__name__}: {e}"))
            print(f"{tag}: FAILED - {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)

    # one manifest for the whole dataset (rebuilt from whatever is on disk)
    total = 0
    with open(out / "manifest.jsonl", "w") as fout:
        for m in sorted(out.glob("*/manifest.jsonl")):
            for line in open(m):
                fout.write(line)
                total += 1
    if failed:
        with open(out / "failed_images.txt", "w") as ff:
            ff.write("\n".join(f"{n}\t{why}" for n, why in failed) + "\n")

    print("\n---------------- summary ----------------")
    print(f"images: {done} processed, {skipped_existing} already done, "
          f"{len(no_boxes)} without boxes, {len(failed)} failed")
    print(f"this run: {n_boxes} boxes, {n_samples} samples "
          f"({n_box_skips} boxes skipped for not fitting {args.window}x{args.window})")
    print(f"{out}/manifest.jsonl: {total} samples in total | {time.time() - t0:.0f}s")
    if failed:
        print(f"failures listed in {out}/failed_images.txt")


if __name__ == "__main__":
    main()