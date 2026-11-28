"""
pixel_core.py — Authentic 16-bit / 32-bit Pixel-Art Rendering Engine
Native resolution: 480x270 (exact 16:9, 1/4 of 1920x1080).
Features vectorized Bayer 4x4 ordered dithering, pixel-snapped reflections,
volumetric pixel light shafts, procedural pixel-art architectural textures,
and custom pixel typography.
"""

import math
import numpy as np
from PIL import Image

W = 480
H = 270

# Standard 4x4 Bayer threshold matrix normalized to [0, 1)
BAYER4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0


def bayer_tile(h, w):
    """Return an (h, w) tiled Bayer 4x4 threshold map in [0, 1)."""
    ty = (h + 3) // 4
    tx = (w + 3) // 4
    return np.tile(BAYER4, (ty, tx))[:h, :w]


BAYER_FULL = bayer_tile(H, W)


def hex_rgb(s):
    s = s.lstrip('#')
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.uint8)


def hex_tup(s):
    s = s.lstrip('#')
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def new_canvas(w=W, h=H, color=(0, 0, 0)):
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    return arr


def new_layer(w=W, h=H):
    """RGBA layer (h, w, 4) uint8."""
    return np.zeros((h, w, 4), dtype=np.uint8)


def ease_in_out(t):
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def ease_out(t):
    t = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - t) ** 3


def ease_in(t):
    t = max(0.0, min(1.0, float(t)))
    return t ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def dither_gradient_v(w, h, stops):
    """
    Create a vertical Bayer-dithered pixel-art sky/backdrop.
    stops: list of (t in [0,1], (r,g,b)) sorted by t.
    Returns (h, w, 3) uint8 with authentic discrete palette bands & Bayer dithering!
    """
    bayer = bayer_tile(h, w)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        mask = (y_norm >= t0) & (y_norm <= t1 if i == len(stops) - 2 else y_norm < t1)
        if not np.any(mask):
            continue
        frac = np.clip((y_norm - t0) / max(1e-6, (t1 - t0)), 0.0, 1.0)
        # Pixel-art stepped transition with Bayer dither
        choose_c1 = (frac > bayer) & mask
        choose_c0 = (~(frac > bayer)) & mask
        out[choose_c0] = c0
        out[choose_c1] = c1
    return out


def dither_blend_rgba(dst, src_rgb, alpha_map):
    """
    Composite src_rgb ((h,w,3) or single color tuple) onto dst (h,w,3)
    using Bayer 4x4 ordered dithering on alpha_map (h,w) in [0,1].
    Creates crisp pixel-art translucency without muddy anti-aliasing!
    """
    h, w = dst.shape[:2]
    bayer = bayer_tile(h, w)
    mask = alpha_map > bayer
    if isinstance(src_rgb, (tuple, list)) or (isinstance(src_rgb, np.ndarray) and src_rgb.ndim == 1):
        dst[mask] = src_rgb
    else:
        dst[mask] = src_rgb[mask]


def blit_rgba(dst, src, x, y, flip_x=False, alpha_scale=1.0, dither_alpha=False):
    """Blit an RGBA sprite/layer onto RGB dst at integer (x, y)."""
    if src is None:
        return
    if flip_x:
        src = src[:, ::-1, :]
    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]
    ix, iy = int(round(x)), int(round(y))

    x0 = max(0, ix)
    y0 = max(0, iy)
    x1 = min(dw, ix + sw)
    y1 = min(dh, iy + sh)
    if x0 >= x1 or y0 >= y1:
        return

    sx0 = x0 - ix
    sy0 = y0 - iy
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    patch = src[sy0:sy1, sx0:sx1]
    a = (patch[:, :, 3].astype(np.float32) / 255.0) * alpha_scale
    if dither_alpha:
        b = bayer_tile(y1 - y0, x1 - x0)
        m = a > b
        dst[y0:y1, x0:x1][m] = patch[:, :, :3][m]
    else:
        # Crisp opaque fast-path for pixel sprites, smooth alpha for semi-transparent layers
        full = a >= 0.99
        semi = (a > 0.01) & (~full)
        roi = dst[y0:y1, x0:x1]
        if np.any(full):
            roi[full] = patch[:, :, :3][full]
        if np.any(semi):
            sa = a[semi, None]
            roi[semi] = np.clip(roi[semi] * (1.0 - sa) + patch[:, :, :3][semi] * sa, 0, 255).astype(np.uint8)


def blit_rgb(dst, src, x, y):
    """Fast blit of RGB image onto RGB dst at integer (x, y)."""
    sh, sw = src.shape[:2]
    dh, dw = dst.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    x0 = max(0, ix)
    y0 = max(0, iy)
    x1 = min(dw, ix + sw)
    y1 = min(dh, iy + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0 = x0 - ix
    sy0 = y0 - iy
    dst[y0:y1, x0:x1] = src[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]


def scale_sprite(sprite, scale):
    """Integer nearest-neighbor upscaling for crisp pixel sprites."""
    if scale == 1:
        return sprite
    return np.repeat(np.repeat(sprite, scale, axis=0), scale, axis=1)


def fill_rect(img, x, y, w, h, color):
    ih, iw = img.shape[:2]
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(iw, int(x + w))
    y1 = min(ih, int(y + h))
    if x0 < x1 and y0 < y1:
        img[y0:y1, x0:x1] = color


def draw_rect_outline(img, x, y, w, h, color, t=1):
    fill_rect(img, x, y, w, t, color)
    fill_rect(img, x, y + h - t, w, t, color)
    fill_rect(img, x, y, t, h, color)
    fill_rect(img, x + w - t, y, t, h, color)


def draw_line(img, x0, y0, x1, y1, color, thickness=1):
    """Crisp integer Bresenham line."""
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    ih, iw = img.shape[:2]
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        if thickness <= 1:
            if 0 <= x0 < iw and 0 <= y0 < ih:
                img[y0, x0] = color
        else:
            r = thickness // 2
            fill_rect(img, x0 - r, y0 - r, thickness, thickness, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def draw_circle(img, cx, cy, r, color, outline=None):
    """Crisp pixel-art filled circle."""
    cx, cy, r = int(round(cx)), int(round(cy)), int(round(r))
    if r <= 0:
        return
    ih, iw = img.shape[:2]
    x0 = max(0, cx - r)
    x1 = min(iw, cx + r + 1)
    y0 = max(0, cy - r)
    y1 = min(ih, cy + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask = dist2 <= r * r + (0.25 if r <= 3 else 0)
    img[y0:y1, x0:x1][mask] = color
    if outline is not None:
        omask = mask & (dist2 >= max(0, (r - 1) ** 2))
        img[y0:y1, x0:x1][omask] = outline


def draw_ellipse(img, cx, cy, rx, ry, color):
    cx, cy = int(round(cx)), int(round(cy))
    rx, ry = max(1, int(round(rx))), max(1, int(round(ry)))
    ih, iw = img.shape[:2]
    x0 = max(0, cx - rx)
    x1 = min(iw, cx + rx + 1)
    y0 = max(0, cy - ry)
    y1 = min(ih, cy + ry + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2 <= 1.0
    img[y0:y1, x0:x1][mask] = color


def draw_polygon(img, pts, color):
    """Crisp scanline-filled pixel polygon (no anti-aliasing)."""
    if len(pts) < 3:
        return
    ih, iw = img.shape[:2]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ymin = max(0, int(math.floor(min(ys))))
    ymax = min(ih - 1, int(math.ceil(max(ys))))
    n = len(pts)
    for y in range(ymin, ymax + 1):
        nodes = []
        j = n - 1
        for i in range(n):
            yi, yj = pts[i][1], pts[j][1]
            xi, xj = pts[i][0], pts[j][0]
            if (yi < y + 0.5 <= yj) or (yj < y + 0.5 <= yi):
                x_int = xi + (y + 0.5 - yi) / (yj - yi) * (xj - xi)
                nodes.append(x_int)
            j = i
        nodes.sort()
        for k in range(0, len(nodes) - 1, 2):
            xa = max(0, int(math.floor(nodes[k])))
            xb = min(iw, int(math.ceil(nodes[k + 1])))
            if xa < xb:
                img[y, xa:xb] = color


def add_pixel_glow(img, cx, cy, radius, color, strength=0.65, dither=True):
    """
    Authentic pixel-art additive radial light halo (Octopath / Eastward style).
    Uses quantized concentric intensity steps + Bayer dithering so it feels
    deliberately pixel-crafted rather than blurry airbrush!
    """
    ih, iw = img.shape[:2]
    r = int(math.ceil(radius))
    if r <= 0:
        return
    x0 = max(0, int(cx - r))
    x1 = min(iw, int(cx + r + 1))
    y0 = max(0, int(cy - r))
    y1 = min(ih, int(cy + r + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / float(radius)
    falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 1.75
    if dither:
        # Quantize into 5 pixel-art lighting bands with Bayer dithering between bands
        steps = 5.0
        scaled = falloff * steps
        base = np.floor(scaled)
        frac = scaled - base
        b = bayer_tile(y1 - y0, x1 - x0)
        q = (base + (frac > b).astype(np.float32)) / steps
        falloff = q * strength
    else:
        falloff = falloff * strength

    roi = img[y0:y1, x0:x1].astype(np.float32)
    col = np.array(color, dtype=np.float32)[None, None, :]
    out = np.clip(roi + col * falloff[:, :, None], 0, 255).astype(np.uint8)
    img[y0:y1, x0:x1] = out


def add_light_cone(img, x_top, y_top, w_top, x_bot, y_bot, w_bot, color, strength=0.42):
    """
    Volumetric pixel-art light cone (streetlights, train headlights, sun shafts)
    with Bayer-dithered pixel edges and vertical attenuation.
    """
    ih, iw = img.shape[:2]
    y0 = max(0, int(min(y_top, y_bot)))
    y1 = min(ih, int(max(y_top, y_bot)) + 1)
    if y0 >= y1:
        return
    # Bounding x
    x_min = max(0, int(min(x_top - w_top, x_bot - w_bot)) - 2)
    x_max = min(iw, int(max(x_top + w_top, x_bot + w_bot)) + 3)
    if x_min >= x_max:
        return

    yy, xx = np.mgrid[y0:y1, x_min:x_max]
    t = np.clip((yy - y_top) / max(1.0, float(y_bot - y_top)), 0.0, 1.0)
    xc = x_top + (x_bot - x_top) * t
    half_w = np.maximum(1.0, (w_top + (w_bot - w_top) * t) * 0.5)
    dx = np.abs(xx - xc) / half_w
    radial = np.clip(1.0 - dx, 0.0, 1.0) ** 1.3
    vert = (1.0 - 0.68 * t) * (t > 0.0)
    raw = radial * vert

    # Quantize to 4 crisp Bayer-dithered steps
    steps = 4.0
    sc = raw * steps
    base = np.floor(sc)
    b = bayer_tile(y1 - y0, x_max - x_min)
    q = (base + ((sc - base) > b).astype(np.float32)) / steps * strength

    roi = img[y0:y1, x_min:x_max].astype(np.float32)
    col = np.array(color, dtype=np.float32)[None, None, :]
    img[y0:y1, x_min:x_max] = np.clip(roi + col * q[:, :, None], 0, 255).astype(np.uint8)


def add_diagonal_shaft(img, x0, y0, angle_deg, length, width_start, width_end, color, strength=0.35):
    """Volumetric diagonal sunbeam / headlight beam using Bayer-dithered steps."""
    ih, iw = img.shape[:2]
    rad = math.radians(angle_deg)
    dx_v, dy_v = math.cos(rad), math.sin(rad)
    nx_v, ny_v = -dy_v, dx_v

    yy, xx = np.mgrid[0:ih, 0:iw]
    rx = xx - x0
    ry = yy - y0
    along = rx * dx_v + ry * dy_v
    perp = np.abs(rx * nx_v + ry * ny_v)

    t = along / max(1.0, float(length))
    in_len = (t >= 0.0) & (t <= 1.0)
    half_w = np.maximum(1.0, (width_start + (width_end - width_start) * np.clip(t, 0, 1)) * 0.5)
    radial = np.clip(1.0 - perp / half_w, 0.0, 1.0) ** 1.35
    fade = np.clip(1.0 - t, 0.0, 1.0) ** 1.15
    raw = np.where(in_len, radial * fade, 0.0)

    steps = 4.0
    sc = raw * steps
    base = np.floor(sc)
    b = bayer_tile(ih, iw)
    q = (base + ((sc - base) > b).astype(np.float32)) / steps * strength

    roi = img.astype(np.float32)
    col = np.array(color, dtype=np.float32)[None, None, :]
    img[:, :] = np.clip(roi + col * q[:, :, None], 0, 255).astype(np.uint8)


def apply_wet_reflection(img, horizon_y, phase=0.0, darken=0.58, tint=(0.82, 0.90, 1.08), ripple_amp=2.2):
    """
    Create crisp pixel-art wet-road / ocean reflection below horizon_y
    with horizontal scanline wave displacement (classic 16-bit water reflection!).
    """
    ih, iw = img.shape[:2]
    hy = clamp(int(horizon_y), 1, ih - 1)
    ref_h = ih - hy
    ys = np.arange(ref_h)
    src_ys = np.clip(hy - 1 - ys, 0, hy - 1)
    ref = img[src_ys, :, :].astype(np.float32)

    # Subtle wave horizontal pixel shifts per row
    for i in range(ref_h):
        depth_t = i / max(1.0, float(ref_h))
        shift = int(round(math.sin(i * 0.55 + phase) * ripple_amp * (0.4 + depth_t)
                          + math.cos(i * 0.23 - phase * 0.7) * (ripple_amp * 0.5)))
        if shift != 0:
            ref[i] = np.roll(ref[i], shift, axis=0)
        # Subtle scanline shimmer darkening on alternating rows
        row_mod = 0.92 if (i % 2 == 0) else 1.04
        ref[i] *= (darken * row_mod) * (1.0 - 0.22 * depth_t)

    ref[:, :, 0] *= tint[0]
    ref[:, :, 1] *= tint[1]
    ref[:, :, 2] *= tint[2]
    img[hy:, :, :] = np.clip(ref, 0, 255).astype(np.uint8)


def apply_vignette_dither(img, strength=0.35):
    """Subtle cinematic dark vignette quantized gently to preserve pixel feel."""
    ih, iw = img.shape[:2]
    yy, xx = np.mgrid[0:ih, 0:iw]
    nx = (xx - iw * 0.5) / (iw * 0.52)
    ny = (yy - ih * 0.5) / (ih * 0.56)
    r2 = nx * nx + ny * ny
    vig = np.clip((r2 - 0.55) / 0.85, 0.0, 1.0) * strength
    # Dithered subtle darkening
    steps = 6.0
    sc = vig * steps
    base = np.floor(sc)
    b = bayer_tile(ih, iw)
    q = (base + ((sc - base) > b).astype(np.float32)) / steps
    img[:, :] = np.clip(img.astype(np.float32) * (1.0 - q[:, :, None]), 0, 255).astype(np.uint8)


def apply_fade(img, factor):
    """Multiply frame brightness by factor in [0, 1] cleanly."""
    if factor >= 0.999:
        return img
    if factor <= 0.001:
        return np.zeros_like(img)
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def crossfade(img_a, img_b, t):
    """Smooth cinematic crossfade between two frames."""
    t = clamp(t, 0.0, 1.0)
    if t <= 0.0:
        return img_a
    if t >= 1.0:
        return img_b
    return np.clip(img_a.astype(np.float32) * (1.0 - t) + img_b.astype(np.float32) * t, 0, 255).astype(np.uint8)


def draw_brick_wall(img, x, y, w, h, base_col, dark_col, mortar_col, hi_col=None, seed=42, bw=10, bh=5):
    """Detailed pixel-art brick wall texture with mortar lines and subtle weathered variation."""
    rng = np.random.default_rng(seed)
    fill_rect(img, x, y, w, h, mortar_col)
    rows = h // bh + 1
    for r in range(rows):
        by = y + r * bh
        offset = (bw // 2) if (r % 2 == 1) else 0
        cols = w // bw + 2
        for c in range(-1, cols):
            bx = x + c * bw + offset
            # Clip to wall rect
            rx0 = max(x, bx + 1)
            ry0 = max(y, by + 1)
            rx1 = min(x + w, bx + bw)
            ry1 = min(y + h, by + bh)
            if rx0 >= rx1 or ry0 >= ry1:
                continue
            v = rng.random()
            if v < 0.25:
                col = dark_col
            elif v > 0.85 and hi_col is not None:
                col = hi_col
            else:
                col = base_col
            img[ry0:ry1, rx0:rx1] = col
            if hi_col is not None and v > 0.45 and ry0 < ry1:
                img[ry0, rx0:rx1] = hi_col


def draw_ivy_vine(img, x, y, length, seed=1, palette=((20, 48, 36), (34, 78, 52), (56, 114, 72)), sway=0.0):
    """Organic pixel-art hanging ivy vine with small pixel leaf clusters."""
    rng = np.random.default_rng(seed)
    cx = float(x)
    for dy in range(length):
        py = y + dy
        if py >= img.shape[0] or py < 0:
            continue
        cx += math.sin(dy * 0.22 + seed) * 0.25 + sway * (dy / max(1.0, float(length))) * 0.15
        ix = int(round(cx))
        if 0 <= ix < img.shape[1]:
            img[py, ix] = palette[0]
        if dy % 3 == 0:
            side = -1 if (dy // 3) % 2 == 0 else 1
            lx = ix + side * (1 + int(rng.integers(0, 2)))
            col = palette[1] if rng.random() < 0.65 else palette[2]
            fill_rect(img, lx, py, 2, 2, col)
            if rng.random() < 0.4:
                fill_rect(img, lx + side, py + 1, 1, 1, palette[0])


def draw_dither_puff(img, cx, cy, rx, ry, color, alpha=0.55, seed=1):
    """
    Authentic Bayer-dithered translucent pixel-art steam/fog puff!
    Creates soft organic cloudy silhouettes without ever looking like solid white circles.
    """
    ih, iw = img.shape[:2]
    cx, cy = int(round(cx)), int(round(cy))
    rx, ry = max(2, int(round(rx))), max(2, int(round(ry)))
    x0 = max(0, cx - rx - 2)
    x1 = min(iw, cx + rx + 3)
    y0 = max(0, cy - ry - 2)
    y1 = min(ih, cy + ry + 3)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    nx = (xx - cx) / float(rx)
    ny = (yy - cy) / float(ry)
    # Subtle angular lumpiness for organic cloud/steam edge
    ang = np.arctan2(ny, nx)
    lump = 1.0 + 0.14 * np.sin(ang * 3.0 + seed) + 0.09 * np.cos(ang * 5.0 - seed * 1.7)
    dist = np.sqrt(nx * nx + ny * ny) / lump
    a_map = np.clip(1.0 - dist, 0.0, 1.0) ** 1.25 * alpha
    b = bayer_tile(y1 - y0, x1 - x0)
    mask = a_map > b
    if np.any(mask):
        roi = img[y0:y1, x0:x1]
        # Subtle blend toward color rather than harsh flat replacement
        c = np.array(color, dtype=np.float32)
        roi_m = roi[mask].astype(np.float32)
        roi[mask] = np.clip(roi_m * 0.35 + c * 0.65, 0, 255).astype(np.uint8)


def draw_pixel_cloud(img, cx, cy, rx, ry, col_top, col_mid, col_bot, seed=10):
    """Sculpted billowy 16-bit cumulus cloud with organic pixel-art lumpy top, shaded crevices, and dithered transitions."""
    rng = np.random.default_rng(seed)
    puffs = [
        (-rx * 0.68, ry * 0.25, rx * 0.38, ry * 0.56),
        (-rx * 0.34, -ry * 0.18, rx * 0.44, ry * 0.78),
        (rx * 0.04, -ry * 0.36, rx * 0.48, ry * 0.92),
        (rx * 0.40, -ry * 0.10, rx * 0.42, ry * 0.72),
        (rx * 0.70, ry * 0.26, rx * 0.34, ry * 0.52),
        (0.0, ry * 0.22, rx * 0.82, ry * 0.48),
    ]
    ih, iw = img.shape[:2]
    x0 = max(0, int(cx - rx * 1.3))
    x1 = min(iw, int(cx + rx * 1.3) + 1)
    y0 = max(0, int(cy - ry * 1.4))
    y1 = min(ih, int(cy + ry * 1.0) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    field = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for px, py, prx, pry in puffs:
        d2 = ((xx - (cx + px)) / max(1.0, prx)) ** 2 + ((yy - (cy + py)) / max(1.0, pry)) ** 2
        field = np.maximum(field, np.clip(1.2 - d2, 0.0, 1.2))
    # Subtle pixel-edge breakup
    wobble = 0.08 * np.sin(xx * 0.35 + seed) * np.cos(yy * 0.4 + seed)
    mask = (field + wobble) >= 0.22
    # Classic flat-ish atmospheric cloud base with gentle wave
    base_y = cy + ry * 0.52 + 2.0 * np.sin(xx * 0.12 + seed)
    mask &= (yy <= base_y)
    if not np.any(mask):
        return

    rel_y = (yy - (cy - ry * 1.2)) / max(1.0, (ry * 1.85))
    # Add puffy internal shading bumps from puff height field
    shade_val = rel_y - (field - 0.5) * 0.28
    b = bayer_tile(y1 - y0, x1 - x0)
    roi = img[y0:y1, x0:x1]
    t1 = np.clip((shade_val - 0.28) / 0.26, 0.0, 1.0)
    t2 = np.clip((shade_val - 0.62) / 0.24, 0.0, 1.0)
    top_m = mask & (t1 <= b)
    mid_m = mask & (t1 > b) & (t2 <= b)
    bot_m = mask & (t2 > b)
    roi[top_m] = col_top
    roi[mid_m] = col_mid
    roi[bot_m] = col_bot


# ==============================================================================
# CRISP 5x7 PIXEL FONT + ORNATE CINEMA TITLE FONT
# ==============================================================================

FONT_5X7 = {
    'A': ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    'B': ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    'C': ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    'D': ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    'E': ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    'F': ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    'G': ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
    'H': ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    'I': ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    'J': ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    'K': ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    'L': ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    'M': ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    'N': ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    'O': ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    'P': ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    'Q': ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    'R': ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    'S': ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    'T': ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    'U': ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    'V': ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    'W': ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    'X': ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    'Y': ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    'Z': ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    '0': ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    '1': ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    '2': ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    '3': ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    '4': ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    '5': ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    '6': ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    '7': ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    '8': ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    '9': ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ':': ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    '.': ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ',': ["00000", "00000", "00000", "00000", "00100", "00100", "01000"],
    '-': ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    '"': ["01010", "01010", "00000", "00000", "00000", "00000", "00000"],
    "'": ["00100", "00100", "00000", "00000", "00000", "00000", "00000"],
    ' ': ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    '•': ["00000", "00000", "00100", "01110", "00100", "00000", "00000"],
}

# Delicate lowercase handwritten-feel pixel glyphs for "Come home."
FONT_SCRIPT_LOWER = {
    'C': ["01110", "10001", "10000", "10000", "10001", "01110", "00000"],
    'o': ["00000", "00000", "01110", "10001", "10001", "01110", "00000"],
    'm': ["00000", "00000", "11010", "10101", "10101", "10001", "00000"],
    'e': ["00000", "00000", "01110", "11111", "10000", "01111", "00000"],
    'h': ["10000", "10000", "11110", "10001", "10001", "10001", "00000"],
    ' ': ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    '.': ["00000", "00000", "00000", "00000", "00110", "00110", "00000"],
}


def draw_pixel_text(img, text, x, y, color, scale=1, spacing=1, center=False, shadow=None, script=False):
    """Draw crisp pixel typography onto img."""
    font = FONT_SCRIPT_LOWER if script else FONT_5X7
    if not script:
        text = text.upper()
    char_w = 5 * scale
    step = char_w + spacing * scale
    total_w = len(text) * step - spacing * scale if text else 0
    sx = int(round(x - total_w / 2)) if center else int(round(x))
    sy = int(round(y))

    for i, ch in enumerate(text):
        glyph = font.get(ch, FONT_5X7.get(ch.upper(), FONT_5X7[' ']))
        cx = sx + i * step
        for row_i, row in enumerate(glyph):
            for col_i, bit in enumerate(row):
                if bit == '1':
                    if shadow is not None:
                        fill_rect(img, cx + col_i * scale + scale, sy + row_i * scale + scale, scale, scale, shadow)
                    fill_rect(img, cx + col_i * scale, sy + row_i * scale, scale, scale, color)


# Bespoke 7x9 Ornate Serif Pixel Display Font for the End Title Card
TITLE_FONT_7X9 = {
    'T': [
        "1111111",
        "1001001",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0011100",
    ],
    'H': [
        "1100011",
        "0100010",
        "0100010",
        "0100010",
        "0111110",
        "0100010",
        "0100010",
        "0100010",
        "1100011",
    ],
    'E': [
        "1111111",
        "0100001",
        "0100000",
        "0100100",
        "0111100",
        "0100100",
        "0100000",
        "0100001",
        "1111111",
    ],
    'L': [
        "1110000",
        "0100000",
        "0100000",
        "0100000",
        "0100000",
        "0100000",
        "0100001",
        "0100001",
        "1111111",
    ],
    'A': [
        "0001000",
        "0011100",
        "0010100",
        "0100010",
        "0100010",
        "0111110",
        "0100010",
        "0100010",
        "1100011",
    ],
    'S': [
        "0111110",
        "1000001",
        "1000000",
        "0110000",
        "0001100",
        "0000010",
        "0000001",
        "1000001",
        "0111110",
    ],
    'R': [
        "1111100",
        "0100010",
        "0100010",
        "0100010",
        "0111100",
        "0101000",
        "0100100",
        "0100010",
        "1100011",
    ],
    'I': [
        "0111110",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0001000",
        "0111110",
    ],
    'N': [
        "1100011",
        "0110010",
        "0111010",
        "0101010",
        "0101110",
        "0100110",
        "0100010",
        "0100010",
        "1100011",
    ],
    'O': [
        "0011100",
        "0100010",
        "1000001",
        "1000001",
        "1000001",
        "1000001",
        "1000001",
        "0100010",
        "0011100",
    ],
    'W': [
        "1100011",
        "0100010",
        "0100010",
        "0101010",
        "0101010",
        "0101010",
        "0110110",
        "0110110",
        "0100010",
    ],
    ' ': [
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
    ],
}


def draw_ornate_title(img, text, cx, y, top_col, bot_col, shadow_col, scale=2, spacing=2):
    """Draw shaded serif pixel display typography with subtle top-to-bottom highlight gradient."""
    text = text.upper()
    widths = [len(TITLE_FONT_7X9.get(ch, TITLE_FONT_7X9[' '])[0]) * scale for ch in text]
    total_w = sum(widths) + max(0, len(text) - 1) * spacing * scale
    cur_x = int(round(cx - total_w / 2))
    sy = int(round(y))
    for ch, cw in zip(text, widths):
        glyph = TITLE_FONT_7X9.get(ch, TITLE_FONT_7X9[' '])
        for r, row in enumerate(glyph):
            t = r / 8.0
            col = (
                int(lerp(top_col[0], bot_col[0], t)),
                int(lerp(top_col[1], bot_col[1], t)),
                int(lerp(top_col[2], bot_col[2], t)),
            )
            for c, bit in enumerate(row):
                if bit == '1':
                    fill_rect(img, cur_x + c * scale + scale, sy + r * scale + scale, scale, scale, shadow_col)
                    fill_rect(img, cur_x + c * scale, sy + r * scale, scale, scale, col)
        cur_x += cw + spacing * scale


def save_png(arr, path):
    Image.fromarray(arr).save(path)
