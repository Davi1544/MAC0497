"""
Generate a struck-through inpainting dataset from segmented boxes.

Layout produced for each source image (<out_root>/<image_stem>/):

    clean.png                  full clean image (saved ONCE)        [window=None, crop_pad=None]
    clean/b0076.png            clean window/crop of box 76 (ONCE per box)  [window / crop modes]
    struck/b0076_v00.png       image with the strike-through
    masks/b0076_v00.png        binary mask, 255 = region to inpaint
    manifest.jsonl             one JSON record per sample
    config.json                settings used for this run

`struck/` and `masks/` share file names, so pairs are trivially matched. All
paths in the manifest are relative to <out_root>, so the dataset can be moved.
To load every sample of every image:

    import json, glob
    records = [json.loads(l) for f in glob.glob("dataset/*/manifest.jsonl")
               for l in open(f)]
"""
import json
import math
import zlib
from pathlib import Path

import cv2
import numpy as np

from strikethrough import draw_strikethrough

try:                                   # newer strikethrough.py exposes this
    from strikethrough import stroke_edge_width
except ImportError:                    # older one computes it inline in color_mask
    def stroke_edge_width(mask, factor=0.4):
        """Same default as color_mask: `factor` x stroke thickness, min 2 px."""
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return 2.0
        dt = cv2.distanceTransform(
            (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 127).astype(np.uint8),
            cv2.DIST_L2, 5)
        thickness_px = 2.0 * np.percentile(dt[dt > 0], 95) if (dt > 0).any() else 4.0
        return max(2.0, factor * thickness_px)

# The parameter set you settled on; anything you pass in `params` overrides it.
DEFAULT_PARAMS = dict(
    regularity=0.01,
    jaggedness=0.1,
    smoothness=0.8,
    thickness=0.08,
    points_per_px=1 / 12,
    vertical_bias_down=0.9,
    color_scale=0.6,
    opacity=0.99,
)


def _binary_mask(mask, p, mask_dilate):
    """Binary training mask (255 = inpaint), dilated to cover the blurred border (3 sigma)."""
    binary = (mask > 127).astype(np.uint8) * 255
    dil = 0
    if mask_dilate and binary.any():
        ew = p.get("edge_width") or stroke_edge_width(mask)
        dil = int(math.ceil(1.5 * ew))              # blur sigma = ew/2 -> border reaches 3 sigma
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1,) * 2)
        binary = cv2.dilate(binary, k)
    return binary, dil


def generate_dataset(
    image,
    boxes,
    image_path,
    out_root="dataset",
    n_variants=3,
    params=None,
    param_ranges=None,
    window=256,
    crop_pad=None,
    base_seed=0,
    mask_dilate=True,
    verbose=True,
):
    """
    For every box, draw `n_variants` different strike-throughs (one box struck
    per sample) and save (struck image, mask) pairs, plus the clean target once.

    image        : the clean image (BGR array, as loaded by cv2.imread).
    boxes        : list of (x, y, w, h).
    image_path   : path of the source image; its stem names the output folder.
    out_root     : root folder; <out_root>/<stem>/ is created if missing.
    n_variants   : strike-throughs per box.
    params       : fixed draw_strikethrough kwargs, merged over DEFAULT_PARAMS.
    param_ranges : {name: (low, high)} sampled uniformly per variant.
    window       : 256 (default) -> every saved image is window x window. For each
                   box, ONE window position is chosen at random (seeded) such that
                   the window contains the box and the strike (+ soft border) of
                   every variant. The window is clamped to the image (real
                   neighbouring pixels, never padding); the same window is used
                   for clean, struck and mask. Boxes whose strike cannot fit are
                   skipped and listed in config.json ("skipped").
                   None -> use crop_pad / full-size instead.
    crop_pad     : only if window is None. A number = padded crops around the box
                   (crop_pad * box height px per side); None = full-size images.
    base_seed    : same seed + same inputs -> identical dataset.
    mask_dilate  : dilate the saved mask by 1.5 x the soft-edge width (3 sigma of
                   the border blur) so it covers the blurred border of the strike.

    Returns the list of manifest records. Existing files are overwritten.
    """
    stem = Path(image_path).stem
    out_root = Path(out_root)
    out_dir = out_root / stem
    H, W = image.shape[:2]
    if window is not None and (H < window or W < window):
        raise ValueError(f"image is {W}x{H}, smaller than the {window}x{window} window")
    per_box_clean = window is not None or crop_pad is not None
    for sub in ("struck", "masks") + (("clean",) if per_box_clean else ()):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    base = {**DEFAULT_PARAMS, **(params or {})}
    ranges = param_ranges or {}
    stem_hash = zlib.crc32(stem.encode())
    if not per_box_clean:
        cv2.imwrite(str(out_dir / "clean.png"), image)

    records, skipped = [], []
    for idx, box in enumerate(boxes):
        x, y, w, h = [int(v) for v in box]

        # per-variant parameters and seeds (identical in every mode)
        specs = []
        for v in range(n_variants):
            rng = np.random.default_rng([base_seed, stem_hash, idx, v])
            p = dict(base)
            for name, (lo, hi) in ranges.items():
                p[name] = float(rng.uniform(lo, hi))
            specs.append((v, p, int(rng.integers(0, 2**31))))

        # ---- decide the saved region and produce (struck, mask) per variant ----
        if window is not None:
            margin = int(0.1 * w + 0.75 * h) + 16           # room for strike + border
            rx0, ry0 = max(0, x - margin), max(0, y - margin)
            rx1, ry1 = min(W, x + w + margin), min(H, y + h + margin)
            region, box_r = image[ry0:ry1, rx0:rx1], (x - rx0, y - ry0, w, h)
            drawn, ux0, uy0, ux1, uy1, fits = [], x, y, x + w, y + h, True
            for v, p, seed in specs:
                st_r, mk_r = draw_strikethrough(region, box_r, seed=seed, **p)
                bin_r, dil = _binary_mask(mk_r, p, mask_dilate)
                ys, xs = np.nonzero(bin_r)
                if len(ys):
                    if ((xs.min() == 0 and rx0 > 0) or (ys.min() == 0 and ry0 > 0) or
                            (xs.max() == bin_r.shape[1] - 1 and rx1 < W) or
                            (ys.max() == bin_r.shape[0] - 1 and ry1 < H)):
                        fits = False                         # strike ran out of the work region
                    ux0, uy0 = min(ux0, rx0 + xs.min()), min(uy0, ry0 + ys.min())
                    ux1, uy1 = max(ux1, rx0 + xs.max() + 1), max(uy1, ry0 + ys.max() + 1)
                drawn.append((v, p, seed, st_r, bin_r, dil))
            if not fits or ux1 - ux0 > window or uy1 - uy0 > window:
                skipped.append({"box_index": idx, "box_xywh": [x, y, w, h],
                                "reason": f"box + strike is {ux1 - ux0}x{uy1 - uy0}, window is {window}"})
                continue
            wrng = np.random.default_rng([base_seed, stem_hash, idx, 10_000])
            wx0 = int(wrng.integers(max(0, ux1 - window), min(ux0, W - window) + 1))
            wy0 = int(wrng.integers(max(0, uy1 - window), min(uy0, H - window) + 1))
            x0, y0, x1, y1 = wx0, wy0, wx0 + window, wy0 + window
            clean = image[y0:y1, x0:x1]
            ox0, oy0, ox1, oy1 = max(rx0, x0), max(ry0, y0), min(rx1, x1), min(ry1, y1)
            outs = []
            for v, p, seed, st_r, bin_r, dil in drawn:
                st = clean.copy()
                mk = np.zeros(clean.shape[:2], np.uint8)
                st[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = st_r[oy0 - ry0:oy1 - ry0, ox0 - rx0:ox1 - rx0]
                mk[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = bin_r[oy0 - ry0:oy1 - ry0, ox0 - rx0:ox1 - rx0]
                outs.append((v, p, seed, st, mk, dil))
        else:
            if crop_pad is None:
                x0, y0, x1, y1 = 0, 0, W, H
            else:
                px, py = int(max(crop_pad * h, 0.06 * w)), int(crop_pad * h)
                x0, y0 = max(0, x - px), max(0, y - py)
                x1, y1 = min(W, x + w + px), min(H, y + h + py)
            clean = image[y0:y1, x0:x1]
            outs = []
            for v, p, seed in specs:
                st, mk = draw_strikethrough(clean, (x - x0, y - y0, w, h), seed=seed, **p)
                bin_m, dil = _binary_mask(mk, p, mask_dilate)
                outs.append((v, p, seed, st, bin_m, dil))

        # ---- save ------------------------------------------------------------
        clean_rel = f"{stem}/clean.png"
        if per_box_clean:
            clean_rel = f"{stem}/clean/b{idx:04d}.png"
            cv2.imwrite(str(out_root / clean_rel), clean)           # once per box
        for v, p, seed, st, mk, dil in outs:
            name = f"b{idx:04d}_v{v:02d}.png"
            cv2.imwrite(str(out_dir / "struck" / name), st)
            cv2.imwrite(str(out_dir / "masks" / name), mk)
            records.append({
                "id": f"{stem}_b{idx:04d}_v{v:02d}",
                "source_image": Path(image_path).name,
                "box_index": idx,
                "variant": v,
                "box_xywh": [x, y, w, h],
                "crop_xyxy": [x0, y0, x1, y1],       # location of the saved image in the source
                "box_in_saved_image": [x - x0, y - y0, w, h],
                "seed": seed,
                "params": {k: (float(val) if isinstance(val, (int, float, np.floating)) else val)
                           for k, val in p.items()},
                "mask_dilation_px": dil,
                "clean": clean_rel,
                "struck": f"{stem}/struck/{name}",
                "mask": f"{stem}/masks/{name}",
            })
        if verbose and ((idx + 1) % 10 == 0 or idx + 1 == len(boxes)):
            print(f"[{stem}] {idx + 1}/{len(boxes)} boxes done")

    with open(out_dir / "manifest.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "config.json", "w") as f:
        json.dump({"source_image": str(image_path), "n_boxes": len(boxes),
                   "n_variants": n_variants, "params": base,
                   "param_ranges": {k: list(v) for k, v in ranges.items()},
                   "window": window, "crop_pad": crop_pad, "base_seed": base_seed,
                   "mask_dilate": mask_dilate, "skipped": skipped}, f, indent=2)
    if verbose:
        print(f"saved {len(records)} samples to {out_dir}"
              + (f" ({len(skipped)} boxes skipped: see config.json)" if skipped else ""))
    return records