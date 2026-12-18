import cv2
import numpy as np


def _catmull_rom(points, samples_per_seg=12, smoothness=1.0):
    """
    Interpolate through `points` (N,2). Each segment is sampled at the same
    parameter values for a linear and a Catmull-Rom version, then blended:
    smoothness=0 -> straight polyline, smoothness=1 -> full spline.
    """
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return p
    padded = np.vstack([p[0], p, p[-1]])  # duplicate endpoints
    t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
    out = []
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        linear = p1 + (p2 - p1) * t
        spline = 0.5 * (
            2 * p1
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3
        )
        out.append((1 - smoothness) * linear + smoothness * spline)
    out.append(p[-1][None, :])
    return np.vstack(out)


def strike_points(box, rng, regularity=0.7, jaggedness=0.3, points_per_px=1 / 25,
                  overshoot=0.03, amp_variation=0.5, vertical_bias_up=0.2,
                  vertical_bias_down=0.6):
    """
    Control points (xs, ys) of the zig-zag, before curve interpolation.

    1. N ~ width points, alternating peak / trough (sign=+1 is low on screen).
    2. Base spacing depends on the stroke type that leaves each point: the
       gap after a trough (up-stroke) scales with (1 - vertical_bias_up), the
       gap after a peak (down-stroke) with (1 - vertical_bias_down); the
       gaps are normalised so the strike spans the same total width. A higher
       bias = shorter horizontal run = a more vertical stroke.
    3. Every point then drifts along the line by N(0, 0.5 * (1-regularity) *
       mean_spacing). Points are NOT re-sorted and the gaps are not clipped,
       so when a gap is small (high bias) and the drift is large (low
       regularity), a point can end up beyond its neighbour (a backward-
       leaning stroke). That is an emergent effect, not a separate random event.
    4. Vertical alternation with amplitude ~ jaggedness * box_height / 2.
    """
    x, y, w, h = box
    n = max(3, int(round(w * points_per_px)))
    x0 = x - overshoot * w
    x1 = x + w + overshoot * w
    yc = y + h / 2.0

    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    if rng.random() < 0.5:
        signs = -signs
    is_up = signs[:-1] > 0                       # segment starts at a trough

    bias = np.where(is_up, vertical_bias_up, vertical_bias_down)
    gaps = np.clip(1.0 - bias, 0.02, 1.0)
    gaps = gaps / gaps.sum() * (x1 - x0)
    xs = x0 + np.concatenate([[0.0], np.cumsum(gaps)])

    spacing = (x1 - x0) / (n - 1)
    xs = xs + rng.normal(0, 0.5 * (1.0 - regularity) * spacing, n)
    xs[0], xs[-1] = x0, x1                       # keep the ends anchored

    amps = jaggedness * h / 2.0 * (1.0 - amp_variation * rng.random(n))
    ys = yc + signs * amps
    return xs, ys


def make_strikethrough_mask(
    image_shape,
    box,
    regularity=0.7,        # 1 = evenly spaced points, 0 = very irregular spacing
    jaggedness=0.3,        # peak vertical offset as a fraction of box height / 2
    thickness=0.08,        # stroke width as a fraction of box height
    smoothness=0.6,        # 0 = sharp polyline, 1 = fully curved
    points_per_px=1 / 25,  # N = width * points_per_px (min 3)
    overshoot=0.03,        # extend line past box edges (fraction of width)
    amp_variation=0.5,     # 0 = every peak same height, 1 = very varied
    vertical_bias_up=0.2,  # 0..1: how steep up-strokes are (0 = no change, 1 = vertical)
    vertical_bias_down=0.6,# 0..1: same for down-strokes (real ones are more vertical)
    seed=None,
):
    """
    Geometry only: returns an anti-aliased uint8 mask (0..255) of the strike.

    See `strike_points` for how the points are placed. Set the two vertical
    biases equal for a symmetric zig-zag.
    """
    rng = np.random.default_rng(seed)
    x, y, w, h = box
    H, W = image_shape[:2]

    xs, ys = strike_points(
        box, rng, regularity, jaggedness, points_per_px, overshoot,
        amp_variation, vertical_bias_up, vertical_bias_down,
    )

    # 4. Connect with curves; thickness proportional to box height
    pts = _catmull_rom(np.stack([xs, ys], axis=1), smoothness=smoothness)
    shift = 4
    pts_fixed = np.round(pts * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
    px_thick = max(1, int(round(thickness * h)))

    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.polylines(
        mask, [pts_fixed], isClosed=False, color=255,
        thickness=px_thick, lineType=cv2.LINE_AA, shift=shift,
    )
    return mask


# ----------------------------------------------------------------------
# Colouring
# ----------------------------------------------------------------------
def _as_3d(img):
    return img[..., None] if img.ndim == 2 else img


def estimate_ink_color(image, box, dark_fraction=0.25):
    """
    Estimate the ink colour of the text inside `box` (call this on the image
    BEFORE any strike is drawn).

    Ink pixels = pixels below the Otsu threshold of the box region. The base
    colour is the per-channel median of the darkest `dark_fraction` of them
    (the darkest pixels are the least contaminated by paper/anti-aliasing).

    Returns (color, spread): per-channel arrays; `spread` is the per-channel
    std of those ink pixels, i.e. how much the real ink varies.
    """
    x, y, w, h = [int(round(v)) for v in box]
    H, W = image.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    region = _as_3d(image)[y0:y1, x0:x1]
    C = region.shape[2]
    gray = region[..., 0] if C == 1 else cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = gray < thr
    if ink.sum() < 20:                                  # fallback: darkest 10%
        ink = gray <= np.percentile(gray, 10)

    g = gray[ink]
    keep = g <= np.percentile(g, dark_fraction * 100)
    pix = region[ink][keep].astype(np.float64)
    return np.median(pix, axis=0), pix.std(axis=0)


def _parse_color(color, n_channels):
    """'#rrggbb' or an (R, G, B) tuple -> float array in the image's channel order."""
    if isinstance(color, str):
        s = color.lstrip("#")
        rgb = [int(s[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        rgb = [float(c) for c in color]
    if n_channels == 1:
        return np.array([0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]])
    return np.array(rgb[::-1], dtype=np.float64)          # RGB -> BGR (OpenCV)


def _blur(a, sigma):
    out = cv2.GaussianBlur(a, (0, 0), sigma)
    return out[..., None] if (a.ndim == 3 and out.ndim == 2) else out


def _interpolate_colors(colors, source, sigma0):
    """
    Fill every pixel with a colour: pixels in `source` keep their own colour,
    the others get a distance-weighted average of nearby source colours
    (normalised Gaussian convolution; the radius doubles until every pixel is
    covered, so the nearest text always wins).
    """
    m = source.astype(np.float32)
    num_in = colors * m[..., None]
    out = colors.copy()
    todo = ~source
    sigma = max(float(sigma0), 1.0)
    max_sigma = max(colors.shape[:2]) * 2.0
    while todo.any():
        den = _blur(m, sigma)
        num = _blur(num_in, sigma)
        ok = todo & (den > (0.05 if sigma < max_sigma else 1e-6))
        out[ok] = num[ok] / den[ok][:, None]
        todo &= ~ok
        if sigma >= max_sigma:
            break
        sigma *= 2.0
    if todo.any():                                   # no source at all (shouldn't happen)
        out[todo] = colors[source].mean(axis=0)
    return out


def _bright_spots(shape, mask_core, n, sigma, strength, rng):
    """Sum of `n` Gaussian blobs centred on random stroke pixels, clipped to `strength`."""
    ys, xs = np.nonzero(mask_core)
    if len(ys) == 0 or n <= 0 or strength <= 0:
        return np.zeros(shape, np.float32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    field = np.zeros(shape, np.float32)
    for i in rng.integers(0, len(ys), n):
        amp = strength * rng.uniform(0.5, 1.0)
        d2 = (yy - ys[i]) ** 2 + (xx - xs[i]) ** 2
        field += amp * np.exp(-d2 / (2.0 * sigma ** 2))
    return np.clip(field, 0, strength)


def stroke_edge_width(mask, factor=0.4):
    """Default soft-edge width (px): `factor` x the stroke thickness (from a distance transform)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 2.0
    dt = cv2.distanceTransform(
        (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 127).astype(np.uint8),
        cv2.DIST_L2, 5)
    thickness_px = 2.0 * np.percentile(dt[dt > 0], 95) if (dt > 0).any() else 4.0
    return max(2.0, factor * thickness_px)


def color_mask(
    image,
    mask,
    box=None,
    opacity=0.95,           # overall stroke opacity: 1 = solid, lower = see-through
    text_color_weight=1.0,  # 1 = colour of the text below, 0 = pure base_color
    color_scale=0.8,        # multiplies the text-derived colour (<1 = darker than the text)
    base_color="#806658",   # '#rrggbb' or (R, G, B); fallback / mixing colour
    edge_trim=1,            # px trimmed from the edge of the letters (anti-aliased pixels aren't used as colour)
    interp_radius=None,     # px; smoothing radius of the interpolation (None = ~8% of box height)
    n_bright_spots=None,    # number of brighter spots (None = ~ box width / (1.5 * box height))
    bright_strength=0.04,   # max brightening: 0.04 = up to 4% of the way toward white
    bright_sigma=None,      # px; size of a bright spot (None = 25% of box height)
    edge_width=None,        # px, sigma = edge_width / 2 (None = 40% of the stroke thickness)
    seed=None,
):
    """
    Paint `mask` onto `image`. Call it on the image BEFORE a strike has been
    drawn over `box`.

    Colour: for every stroke pixel, the colour of the text underneath. Text
    pixels = below the Otsu threshold of the box region, eroded by `edge_trim`
    px so the lighter, anti-aliased letter edges aren't used as colour sources
    (falls back to untrimmed text for very thin strokes). Sources keep their
    own colour; every other pixel is interpolated from the nearby sources
    (`interp_radius`), then multiplied by `color_scale`: a strike is usually
    darker than the thin, blurred text under it. The result is mixed with
    `base_color` by `text_color_weight`.

    Noise: `n_bright_spots` random points on the stroke get a Gaussian
    (`bright_sigma`) brightening toward white, at most `bright_strength`.

    Border: the mask is blurred (sigma = edge_width / 2), so border pixels get
    a lower opacity and blend with whatever is underneath them.

    Returns the painted image (the mask you passed in is the strike's mask).
    """
    rng = np.random.default_rng(seed)
    C = 1 if image.ndim == 2 else image.shape[2]
    base = _parse_color(base_color, C).astype(np.float32)
    H, W = mask.shape
    bh = box[3] if box is not None else 100
    bw = box[2] if box is not None else 100

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return image.copy()
    if edge_width is None:
        edge_width = stroke_edge_width(mask)
    sigma = edge_width / 2.0
    pad = int(np.ceil(3 * sigma)) + 2
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)
    sub_mask = mask[y0:y1, x0:x1].astype(np.float32) / 255.0
    core = sub_mask > 0.5
    if sigma > 0:
        sub_mask = cv2.GaussianBlur(sub_mask, (0, 0), sigma)
    sub = _as_3d(image)[y0:y1, x0:x1].astype(np.float32)

    # ---- colour of the text underneath ---------------------------------
    field = np.broadcast_to(base, sub.shape).copy()
    if box is not None and text_color_weight > 0:
        bx, by, bww, bhh = [int(round(v)) for v in box]
        reg = _as_3d(image)[max(0, by):min(H, by + bhh), max(0, bx):min(W, bx + bww)]
        gray_reg = reg[..., 0] if C == 1 else cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY)
        thr, _ = cv2.threshold(gray_reg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if (gray_reg < thr).sum() >= 20:
            gray_sub = sub[..., 0] if C == 1 else cv2.cvtColor(
                np.clip(sub, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            ink = gray_sub < thr
            source = ink
            if edge_trim > 0:
                k = np.ones((2 * int(edge_trim) + 1,) * 2, np.uint8)
                trimmed = cv2.erode(ink.astype(np.uint8), k) > 0
                if trimmed.sum() >= max(10, 0.2 * ink.sum()):
                    source = trimmed
            if source.sum() >= 10:
                r = interp_radius if interp_radius is not None else max(3.0, 0.08 * bh)
                text_field = np.clip(_interpolate_colors(sub, source, r) * color_scale, 0, 255)
                field = (1 - text_color_weight) * base + text_color_weight * text_field

    # ---- a few slightly brighter spots ---------------------------------
    n_spots = n_bright_spots if n_bright_spots is not None else max(2, int(round(bw / (1.5 * bh))))
    b_sigma = bright_sigma if bright_sigma is not None else 0.25 * bh
    spots = _bright_spots(core.shape, core, n_spots, b_sigma, bright_strength, rng)
    field = field + (255.0 - field) * spots[..., None]
    field = np.clip(field, 0, 255).astype(np.float32)

    alpha = (sub_mask * opacity)[..., None]
    out_sub = np.clip(sub * (1 - alpha) + field * alpha, 0, 255).astype(image.dtype)

    out = image.copy()
    out[y0:y1, x0:x1] = out_sub[..., 0] if image.ndim == 2 else out_sub
    return out


def draw_strikethrough(image, box, seed=None, **kwargs):
    """
    make_strikethrough_mask + color_mask. Returns (struck_image, mask).

    Geometry kwargs (regularity, jaggedness, thickness, smoothness,
    points_per_px, overshoot, amp_variation, vertical_bias_up,
    vertical_bias_down) go to make_strikethrough_mask; colour kwargs (opacity,
    text_color_weight, color_scale, base_color, edge_trim, interp_radius,
    n_bright_spots, bright_strength, bright_sigma, edge_width) go to color_mask.
    """
    color_keys = {"opacity", "text_color_weight", "color_scale", "base_color", "edge_trim",
                  "interp_radius", "n_bright_spots", "bright_strength",
                  "bright_sigma", "edge_width"}
    color_kw = {k: v for k, v in kwargs.items() if k in color_keys}
    mask_kw = {k: v for k, v in kwargs.items() if k not in color_keys}

    rng = np.random.default_rng(seed)
    mask = make_strikethrough_mask(
        image.shape, box, seed=int(rng.integers(0, 2**31)), **mask_kw
    )
    out = color_mask(image, mask, box=box, seed=int(rng.integers(0, 2**31)), **color_kw)
    return out, mask


def strike_all_boxes(image, boxes, p_strike=1.0, seed=None, **kwargs):
    """
    Apply draw_strikethrough to every detected box (optionally a random
    subset via p_strike). Returns (struck_image, combined_mask).
    """
    rng = np.random.default_rng(seed)
    out = image.copy()
    combined = np.zeros(image.shape[:2], dtype=np.uint8)
    for box in boxes:
        if rng.random() > p_strike:
            continue
        out, m = draw_strikethrough(
            out, box, seed=int(rng.integers(0, 2**31)), **kwargs
        )
        combined = np.maximum(combined, m)
    return out, combined


# ----------------------------------------------------------------------
# Preview helpers
# ----------------------------------------------------------------------
import itertools
import textwrap
import math
import matplotlib.pyplot as plt


def param_grid(**ranges):
    """
    param_grid(regularity=[0.9, 0.4], jaggedness=[0.1, 0.5])
    -> list of dicts, one per combination (4 here).
    """
    keys = list(ranges)
    return [dict(zip(keys, vals)) for vals in itertools.product(*ranges.values())]


def preview_strikethroughs(
    image, box, param_sets=None, pad=0.25, seed=0, figsize_per=(5, 3),
    ncols=None, **fixed
):
    """
    One row per parameter set, three columns: the clean image, the strike
    mask, and the struck image (cropped around `box`).

    param_sets : list of dicts of draw_strikethrough kwargs, e.g. from
                 param_grid(). Defaults to a (regularity, jaggedness) grid.
    fixed      : kwargs applied to every row (e.g. thickness=0.1).
    ncols      : ignored (kept so older calls still work).
    The same seed is used for every row, so differences come from the
    parameters only (change `seed` to see a different random draw).
    """
    if param_sets is None:
        param_sets = param_grid(regularity=[0.9, 0.5, 0.1], jaggedness=[0.1, 0.4, 0.8])

    x, y, w, h = box
    H, W = image.shape[:2]
    px, py = int(w * pad * 0.2), int(h * pad)
    x0, x1 = max(0, x - px), min(W, x + w + px)
    y0, y1 = max(0, y - py), min(H, y + h + py)

    def show(ax, img, title, gray=False):
        crop = img[y0:y1, x0:x1]
        if gray or crop.ndim == 2:
            ax.imshow(crop, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    nrows = len(param_sets)
    fig, axes = plt.subplots(
        nrows, 3, figsize=(figsize_per[0] * 3, figsize_per[1] * nrows), squeeze=False
    )
    for row, params in zip(axes, param_sets):
        out, mask = draw_strikethrough(image, box, seed=seed, **{**fixed, **params})
        label = textwrap.fill(
            ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                      for k, v in params.items()), width=50)
        show(row[0], image, "clean")
        show(row[1], mask, "mask", gray=True)
        show(row[2], out, label)

    plt.tight_layout()
    plt.show()