"""
scenes_part2.py — Shots 6 through 10 of "THE LAST TRAIN TO NOWHERE"
Natural, vibrant, lifelike 16-bit/32-bit studio color palettes:
warm oak & mahogany wood, turquoise ocean, emerald forests, realistic blue skies,
crisp white clouds, golden-orange sunset sunlight, lush green meadows, colorful wildflowers.
"""

import math
import numpy as np
from pixel_core import (
    W, H, new_canvas, new_layer, dither_gradient_v, blit_rgba, blit_rgb,
    fill_rect, draw_rect_outline, draw_line, draw_circle, draw_ellipse,
    draw_polygon, add_pixel_glow, add_light_cone, add_diagonal_shaft,
    apply_wet_reflection, apply_vignette_dither, apply_fade,
    draw_pixel_cloud, draw_dither_puff, draw_pixel_text, draw_ornate_title,
    ease_in_out, ease_out, ease_in, lerp, clamp, scale_sprite, bayer_tile
)
from sprites import (
    boy_side_sprite, grandfather_sprite, reunion_embrace_sprite,
    girl_balloon_sprite, old_man_newspaper_sprite, window_woman_sprite,
    draw_train_side
)


def _draw_sakura_cluster(img, cx, cy, rx, ry, seed=1):
    """Dappled 16-bit pixel-art sakura foliage in natural coral-pink, soft blush, and sunlit white-cream (NO purple)."""
    ih, iw = img.shape[:2]
    rng = np.random.default_rng(seed)
    x0 = max(0, int(cx - rx - 4))
    x1 = min(iw, int(cx + rx + 5))
    y0 = max(0, int(cy - ry - 4))
    y1 = min(ih, int(cy + ry + 5))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    nx = (xx - cx) / max(1.0, float(rx))
    ny = (yy - cy) / max(1.0, float(ry))
    ang = np.arctan2(ny, nx)
    scallop = 1.0 + 0.14 * np.sin(ang * 7.0 + seed) + 0.09 * np.cos(ang * 13.0 - seed * 2)
    d = np.sqrt(nx * nx + ny * ny) / scallop
    clump = (np.sin(xx * 0.55 + seed) * np.cos(yy * 0.62 - seed)
             + 0.6 * np.sin((xx + yy) * 0.35 + seed * 3)) * 0.22
    mask = (d + clump * 0.45) <= 1.0
    if not np.any(mask):
        return

    light = -nx * 0.42 - ny * 0.55 + clump * 1.15
    # Warm natural sakura blossom palette (warm rose-coral -> blush pink -> sunlit white-cream)
    c_shd  = (176, 86, 92)
    c_deep = (212, 118, 124)
    c_mid  = (242, 162, 170)
    c_lit  = (255, 208, 212)
    c_gold = (255, 244, 236)

    roi = img[y0:y1, x0:x1]
    roi[mask & (light < -0.28)] = c_shd
    roi[mask & (light >= -0.28) & (light < 0.02)] = c_deep
    roi[mask & (light >= 0.02) & (light < 0.32)] = c_mid
    roi[mask & (light >= 0.32) & (light < 0.62)] = c_lit
    roi[mask & (light >= 0.62)] = c_gold

    for si in range(max(3, int(rx // 5))):
        sx = int(cx - rx * 0.75 + rng.random() * rx * 1.5)
        sy = int(cy + ry * 0.65 + rng.random() * 6)
        slen = int(rng.integers(3, 8))
        for dy in range(slen):
            col = c_lit if dy % 2 == 0 else c_mid
            fill_rect(img, sx + (dy % 2), sy + dy, 2, 1, col)


def _draw_cherry_tree(img, trunk_x, ground_y, scale=1.0, seed=707):
    """Lush 16-bit cherry blossom tree with natural brown oak bark & sunlit pink-white blossoms."""
    s = scale
    bark_d = (78, 48, 32)
    bark_m = (114, 72, 46)
    bark_h = (164, 112, 70)
    bark_rim = (238, 178, 108)

    draw_polygon(img, [
        (trunk_x - int(15 * s), ground_y),
        (trunk_x - int(8 * s), ground_y - int(22 * s)),
        (trunk_x - int(6 * s), ground_y - int(58 * s)),
        (trunk_x + int(7 * s), ground_y - int(58 * s)),
        (trunk_x + int(10 * s), ground_y - int(20 * s)),
        (trunk_x + int(17 * s), ground_y),
    ], bark_d)
    draw_polygon(img, [
        (trunk_x - int(6 * s), ground_y),
        (trunk_x - int(3 * s), ground_y - int(54 * s)),
        (trunk_x + int(4 * s), ground_y - int(54 * s)),
        (trunk_x + int(8 * s), ground_y),
    ], bark_m)
    draw_line(img, trunk_x - int(7 * s), ground_y - int(2 * s), trunk_x - int(4 * s), ground_y - int(54 * s), bark_h, thickness=max(1, int(2 * s)))
    draw_line(img, trunk_x - int(8 * s), ground_y - int(4 * s), trunk_x - int(5 * s), ground_y - int(52 * s), bark_rim, thickness=1)

    back_clusters = [
        (-52, -74, 24, 16), (-22, -88, 28, 18), (18, -84, 28, 18), (48, -72, 24, 16),
    ]
    for idx, (dx, dy, rx, ry) in enumerate(back_clusters):
        _draw_sakura_cluster(img, trunk_x + int(dx * s), ground_y + int(dy * s), int(rx * s), int(ry * s), seed=seed + idx * 11)

    draw_line(img, trunk_x, ground_y - int(44 * s), trunk_x - int(44 * s), ground_y - int(78 * s), bark_d, thickness=max(2, int(5 * s)))
    draw_line(img, trunk_x, ground_y - int(48 * s), trunk_x + int(44 * s), ground_y - int(80 * s), bark_d, thickness=max(2, int(5 * s)))
    draw_line(img, trunk_x, ground_y - int(54 * s), trunk_x - int(10 * s), ground_y - int(92 * s), bark_d, thickness=max(2, int(4 * s)))
    draw_line(img, trunk_x - int(16 * s), ground_y - int(58 * s), trunk_x - int(32 * s), ground_y - int(94 * s), bark_m, thickness=max(1, int(3 * s)))
    draw_line(img, trunk_x + int(18 * s), ground_y - int(62 * s), trunk_x + int(34 * s), ground_y - int(96 * s), bark_m, thickness=max(1, int(3 * s)))

    front_clusters = [
        (-50, -84, 26, 17), (-28, -100, 28, 19), (0, -108, 32, 20),
        (28, -98, 28, 19), (50, -82, 25, 17), (-24, -74, 24, 15),
        (6, -80, 28, 17), (34, -72, 23, 15),
    ]
    for idx, (dx, dy, rx, ry) in enumerate(front_clusters):
        _draw_sakura_cluster(img, trunk_x + int(dx * s), ground_y + int(dy * s), int(rx * s), int(ry * s), seed=seed + 50 + idx * 17)


def _draw_cottage(img, x, y_ground, scale=1.0):
    """Charming countryside honey-brown wooden cottage with warm terracotta-orange roof & glowing windows."""
    s = scale
    w = int(96 * s)
    h = int(52 * s)
    y0 = y_ground - h

    # Natural warm gray stone foundation
    fill_rect(img, x - int(2 * s), y_ground - int(7 * s), w + int(4 * s), int(7 * s), (118, 112, 102))
    # Rich honey-brown natural timber walls
    fill_rect(img, x, y0, w, h - int(6 * s), (156, 102, 62))
    fill_rect(img, x + int(4 * s), y0 + int(2 * s), w - int(8 * s), h - int(10 * s), (188, 128, 80))
    for ry in range(y0 + int(6 * s), y_ground - int(8 * s), max(2, int(5 * s))):
        fill_rect(img, x, ry, w, 1, (124, 78, 46))
    fill_rect(img, x, y0, int(4 * s), h, (112, 68, 40))
    fill_rect(img, x + w - int(4 * s), y0, int(4 * s), h, (112, 68, 40))

    # Red-brick chimney
    fill_rect(img, x + int(68 * s), y0 - int(32 * s), int(12 * s), int(26 * s), (164, 74, 52))
    fill_rect(img, x + int(66 * s), y0 - int(34 * s), int(16 * s), int(4 * s), (196, 94, 64))

    # Vibrant warm terracotta-orange shingled roof
    draw_polygon(img, [
        (x - int(12 * s), y0 + int(4 * s)),
        (x + w // 2, y0 - int(30 * s)),
        (x + w + int(12 * s), y0 + int(4 * s)),
    ], (168, 66, 44))
    draw_polygon(img, [
        (x - int(8 * s), y0 + int(2 * s)),
        (x + w // 2, y0 - int(26 * s)),
        (x + w // 2 + int(8 * s), y0 + int(2 * s)),
    ], (212, 94, 54))
    draw_line(img, x - int(12 * s), y0 + int(3 * s), x + w // 2, y0 - int(30 * s), (252, 188, 104), thickness=max(1, int(2 * s)))

    # Wooden front door
    dx = x + int(16 * s)
    dy = y_ground - int(32 * s)
    fill_rect(img, dx, dy, int(18 * s), int(26 * s), (102, 58, 34))
    fill_rect(img, dx + int(2 * s), dy + int(2 * s), int(14 * s), int(22 * s), (138, 82, 48))
    fill_rect(img, dx + int(12 * s), dy + int(13 * s), int(2 * s), int(2 * s), (252, 218, 122))

    # Warm amber glowing windows
    for wx_off in [46, 70]:
        wx = x + int(wx_off * s)
        wy = y0 + int(14 * s)
        ww, wh = int(16 * s), int(18 * s)
        fill_rect(img, wx - int(2 * s), wy - int(2 * s), ww + int(4 * s), wh + int(4 * s), (98, 58, 36))
        fill_rect(img, wx, wy, ww, wh, (255, 224, 132))
        fill_rect(img, wx + int(2 * s), wy + int(2 * s), ww - int(4 * s), wh - int(6 * s), (255, 248, 206))
        fill_rect(img, wx + ww // 2, wy, max(1, int(s)), wh, (112, 68, 42))
        fill_rect(img, wx, wy + wh // 2, ww, max(1, int(s)), (112, 68, 42))
        add_pixel_glow(img, wx + ww // 2, wy + wh // 2, int(24 * s), (255, 212, 118), strength=0.28)


def _draw_wildflowers(img, x0, x1, y_top, y_bot, count=55, seed=888):
    """Scatter colorful natural wildflowers (red, yellow, blue, white, orange) across sunlit green grass."""
    rng = np.random.default_rng(seed)
    colors = [
        (242, 82, 72),   # poppy red
        (255, 218, 72),  # buttercup yellow
        (255, 250, 240), # daisy white
        (88, 168, 236),  # forget-me-not sky blue
        (252, 148, 66),  # marigold orange
    ]
    for i in range(count):
        fx = int(rng.integers(x0, x1))
        fy = int(rng.integers(y_top, y_bot))
        # Tiny dark green stem + bright blossom pixel cluster
        fill_rect(img, fx, fy + 1, 1, 2, (46, 118, 44))
        fill_rect(img, fx, fy, 2, 2, colors[i % len(colors)])


def _draw_petals(img, f, count=70, slow_factor=1.0, seed=909):
    """Animated drifting sakura cherry blossom petals in natural blush pink & crisp white."""
    rng = np.random.default_rng(seed)
    xs0 = rng.uniform(0, W + 80, size=count)
    ys0 = rng.uniform(-20, H, size=count)
    sp = rng.uniform(0.6, 1.8, size=count)
    sz = rng.choice([2, 2, 3, 4], size=count)
    cols = [(255, 224, 228), (252, 186, 196), (255, 248, 246), (242, 152, 166)]
    for i in range(count):
        t_p = f * slow_factor * sp[i]
        px = int((xs0[i] - t_p * 2.1 + math.sin(t_p * 0.11 + i) * 14) % (W + 40)) - 20
        py = int((ys0[i] + t_p * 0.95 + math.cos(t_p * 0.09 + i * 2) * 8) % (H + 20)) - 10
        col = cols[i % len(cols)]
        s = int(sz[i])
        fill_rect(img, px, py, s, max(1, s - 1), col)
        if s >= 3:
            fill_rect(img, px + 1, py + 1, 1, 1, (255, 252, 250))


# ==============================================================================
# SHOT 6 — THE PASSENGERS (168 frames, 0:34–0:41)
# ==============================================================================

class Shot6ThePassengers:
    def __init__(self):
        # Rich warm natural varnished oak & mahogany railway carriage interior!
        self.cw = 560
        self.bg = new_canvas(self.cw, H, (68, 42, 28))

        fill_rect(self.bg, 0, 0, self.cw, 44, (86, 54, 34))
        fill_rect(self.bg, 0, 44, self.cw, 4, (216, 168, 78))
        fill_rect(self.bg, 0, 48, self.cw, 118, (112, 68, 42))
        fill_rect(self.bg, 0, 56, self.cw, 2, (226, 180, 86))
        fill_rect(self.bg, 0, 62, self.cw, 1, (176, 134, 66))
        for rx in range(20, self.cw, 64):
            fill_rect(self.bg, rx, 48, 3, 18, (186, 142, 68))

        # Arched carriage windows showing realistic dusk sky blue outside!
        self.win_xs = [34, 132, 230, 328, 426]
        win_sky = dither_gradient_v(68, 74, [
            (0.0, (44, 84, 128)),
            (0.6, (76, 124, 162)),
            (1.0, (124, 154, 168)),
        ])
        for wx in self.win_xs:
            fill_rect(self.bg, wx - 4, 68, 76, 82, (76, 46, 28))
            blit_rgb(self.bg, win_sky, wx, 72)
            draw_rect_outline(self.bg, wx - 2, 70, 72, 78, (206, 158, 76), 2)
            # Rich warm forest-green velvet window curtains!
            fill_rect(self.bg, wx, 72, 7, 74, (44, 88, 58))
            fill_rect(self.bg, wx + 61, 72, 7, 74, (44, 88, 58))
            fill_rect(self.bg, wx + 6, 72, 2, 74, (74, 128, 84))
            fill_rect(self.bg, wx + 60, 72, 2, 74, (74, 128, 84))

        # Natural wood wainscoting & warm crimson-red plush bench seats
        fill_rect(self.bg, 0, 152, self.cw, 58, (96, 56, 36))
        fill_rect(self.bg, 0, 150, self.cw, 3, (212, 164, 78))
        for bx in [24, 122, 220, 318, 416]:
            fill_rect(self.bg, bx, 158, 86, 36, (148, 46, 44))
            fill_rect(self.bg, bx + 2, 160, 82, 16, (178, 62, 56))
            fill_rect(self.bg, bx - 2, 188, 90, 12, (122, 36, 36))
            fill_rect(self.bg, bx - 2, 188, 90, 2, (204, 84, 72))
            fill_rect(self.bg, bx - 4, 174, 5, 28, (118, 72, 42))
            fill_rect(self.bg, bx + 85, 174, 5, 28, (118, 72, 42))

        # Warm honey-oak wooden floor & red carpet aisle runner
        fill_rect(self.bg, 0, 206, self.cw, 64, (92, 58, 36))
        fill_rect(self.bg, 0, 220, self.cw, 34, (134, 42, 40))
        fill_rect(self.bg, 0, 220, self.cw, 2, (224, 176, 82))
        fill_rect(self.bg, 0, 252, self.cw, 2, (224, 176, 82))

        self.lamp_xs = [68, 166, 264, 362, 460]
        for lx in self.lamp_xs:
            fill_rect(self.bg, lx - 2, 28, 5, 12, (198, 152, 72))
            draw_circle(self.bg, lx, 44, 7, (255, 248, 212), outline=(218, 170, 78))

    def render(self, f, n_frames):
        full = self.bg.copy()

        for wx in self.win_xs:
            for ri in range(8):
                rx = wx + 10 + (ri * 7) % 48
                ry = 76 + int((ri * 13 + f * 2.4) % 64)
                draw_line(full, rx, ry, rx - 1, min(144, ry + 5), (176, 206, 224))

        om = scale_sprite(old_man_newspaper_sprite(phase=f * 0.08), 2)
        blit_rgba(full, om, 134, 122)

        turn_t = ease_in_out(clamp((f - 104) / 26.0, 0.0, 1.0))
        girl = scale_sprite(girl_balloon_sprite(turn_t=turn_t, phase=f * 0.11), 2)
        blit_rgba(full, girl, 326, 98)

        wom = scale_sprite(window_woman_sprite(phase=f * 0.09), 2)
        blit_rgba(full, wom, 434, 126)

        fill_rect(full, 54, 146, 24, 44, (86, 62, 46))
        draw_circle(full, 66, 136, 9, (112, 82, 62))

        walk_t = clamp(f / 92.0, 0.0, 1.0)
        boy_x = int(lerp(42, 224, ease_out(walk_t)))
        pose = 'walk' if walk_t < 0.98 else 'idle'
        frozen = f >= 122
        boy_spr = boy_side_sprite(
            pose=pose,
            phase=f * 0.22 if not frozen else 0.0,
            lighting='warm',
            surprised=frozen,
            blink=(f in (62, 63, 64))
        )
        boy_big = scale_sprite(boy_spr, 2)
        draw_ellipse(full, boy_x + 28, 242, 18, 4, (74, 24, 24))
        blit_rgba(full, boy_big, boy_x, 156)

        for lx in self.lamp_xs:
            add_light_cone(full, lx, 46, 18, lx, 250, 124, (255, 214, 122), strength=0.20)
            add_pixel_glow(full, lx, 44, 38, (255, 232, 154), strength=0.38)

        for di in range(28):
            dx = int((di * 23 + math.sin(f * 0.05 + di) * 14) % self.cw)
            dy = int(68 + (di * 17 + math.cos(f * 0.04 + di * 2) * 10) % 168)
            fill_rect(full, dx, dy, 1, 1, (255, 242, 186))

        pan_x = int(round(lerp(0, 68, ease_in_out(clamp(f / 96.0, 0.0, 1.0)))))
        img = full[:, pan_x:pan_x + W].copy()

        if f >= 96:
            zt = ease_in_out(clamp((f - 96) / 42.0, 0.0, 1.0))
            zoom = 1.0 + zt * 0.17
            cw = int(round(W / zoom))
            ch = int(round(H / zoom))
            cx0 = clamp(int(round(252 - cw * 0.5)), 0, W - cw)
            cy0 = clamp(int(round(146 - ch * 0.5)), 0, H - ch)
            crop = img[cy0:cy0 + ch, cx0:cx0 + cw]
            iy = np.linspace(0, ch - 1, H).astype(np.int32)
            ix = np.linspace(0, cw - 1, W).astype(np.int32)
            img = crop[iy][:, ix]

        apply_vignette_dither(img, strength=0.22)
        return img


# ==============================================================================
# SHOT 7 — THE REVELATION (192 frames, 0:41–0:49)
# ==============================================================================

class Shot7TheRevelation:
    def __init__(self):
        # Realistic crystal-clear cerulean-to-golden-horizon twilight sky (ZERO purple/violet!)
        self.cosmic_sky = dither_gradient_v(W, 172, [
            (0.00, (24, 64, 114)),    # natural deep evening sky blue
            (0.28, (42, 102, 156)),   # realistic cerulean blue
            (0.55, (76, 150, 192)),   # luminous sky azure
            (0.80, (148, 202, 212)),  # bright horizon aqua-mist
            (1.00, (242, 212, 152)),  # warm golden dawn horizon
        ])
        # Soft luminous silver-white starlight cloud ribbon (natural warm-white, NO purple!)
        yy, xx = np.mgrid[0:172, 0:W]
        dist_mw = np.abs((yy - 135) + (xx - 140) * 0.34)
        mw_int = np.clip(1.0 - dist_mw / 46.0, 0.0, 1.0) ** 1.6
        b = bayer_tile(172, W)
        m1 = (mw_int * 0.72) > b
        m2 = (mw_int * 0.38) > b
        self.cosmic_sky[m1] = np.clip(self.cosmic_sky[m1].astype(np.int32) + np.array([34, 48, 52]), 0, 255).astype(np.uint8)
        self.cosmic_sky[m2] = np.clip(self.cosmic_sky[m2].astype(np.int32) + np.array([48, 52, 44]), 0, 255).astype(np.uint8)

        # Crisp white clouds glowing gently in the twilight sky
        draw_pixel_cloud(self.cosmic_sky, 168, 46, 52, 13, (255, 254, 248), (222, 232, 238), (156, 184, 206), seed=71)
        draw_pixel_cloud(self.cosmic_sky, 378, 54, 58, 14, (255, 252, 242), (232, 234, 228), (168, 192, 206), seed=72)

        # Crisp white-cream Crescent Moon upper left
        draw_circle(self.cosmic_sky, 76, 42, 14, (255, 252, 228))
        draw_circle(self.cosmic_sky, 82, 38, 12, (34, 84, 136))
        add_pixel_glow(self.cosmic_sky, 76, 42, 34, (242, 248, 255), strength=0.28)

        rng = np.random.default_rng(707)
        self.stars = [(int(rng.integers(0, W)), int(rng.integers(4, 128)), float(rng.random())) for _ in range(150)]
        self.orbs = [
            (float(rng.uniform(0, W)), float(rng.uniform(35, 160)),
             float(rng.uniform(0.5, 1.4)), int(rng.integers(0, 3)))
            for _ in range(95)
        ]

    def _render_part_a_window_morph(self, f):
        t = f / 83.0
        img = new_canvas(W, H, (88, 54, 34))

        wx, wy, ww, wh = 94, 26, 352, 192
        # Realistic evening blue sky warming into clear azure & golden dawn!
        win_sky = dither_gradient_v(ww, wh, [
            (0.0, (int(lerp(36, 44, t)), int(lerp(72, 114, t)), int(lerp(116, 168, t)))),
            (0.55, (int(lerp(68, 102, t)), int(lerp(112, 174, t)), int(lerp(152, 204, t)))),
            (1.0, (int(lerp(136, 238, t)), int(lerp(144, 208, t)), int(lerp(138, 152, t)))),
        ])
        blit_rgb(img, win_sky, wx, wy)

        speed = 5.0 + t * 14.0
        scroll = f * speed

        city_a = clamp(1.0 - max(0.0, t - 0.18) / 0.35, 0.0, 1.0)
        forest_a = clamp((t - 0.15) / 0.25, 0.0, 1.0) * clamp(1.0 - max(0.0, t - 0.52) / 0.25, 0.0, 1.0)
        ocean_a = clamp((t - 0.52) / 0.30, 0.0, 1.0)

        horizon_y = wy + 132

        if city_a > 0.02:
            # Natural brownstone & terracotta city buildings rushing past
            for i in range(14):
                bx = wx + int((i * 44 - scroll) % (ww + 60)) - 30
                bh = int((45 + (i * 23) % 72) * city_a)
                if bh > 3:
                    bc = (108, 72, 54) if i % 2 == 0 else (96, 84, 68)
                    fill_rect(img, bx, horizon_y - bh, 34, bh, bc)
                    for wy_b in range(horizon_y - bh + 8, horizon_y - 6, 10):
                        fill_rect(img, bx + 4, wy_b, 14, 3, (254, 212, 112))

        if forest_a > 0.02:
            # VIBRANT LUSH EMERALD & PINE GREEN FORESTS replacing the buildings!
            for i in range(28):
                tx = wx + int((i * 22 - scroll * 1.15) % (ww + 40)) - 20
                th = int((26 + (i * 19) % 46) * forest_a)
                if th > 4:
                    draw_polygon(img, [(tx, horizon_y - th), (tx - 12, horizon_y), (tx + 12, horizon_y)], (46, 128, 62))
                    draw_polygon(img, [(tx, horizon_y - int(th * 0.7)), (tx - 15, horizon_y), (tx + 15, horizon_y)], (32, 98, 52))
                    draw_polygon(img, [(tx, horizon_y - th), (tx - 5, horizon_y - int(th * 0.4)), (tx + 2, horizon_y - int(th * 0.4))], (86, 168, 78))

        # Streetlights lifting upward into warm sparkling stars!
        for si in range(24):
            sx = wx + int((si * 36 - scroll * (1.2 - t * 0.65)) % ww)
            lift = ease_in_out(clamp((t - 0.22) / 0.55, 0.0, 1.0))
            base_y = horizon_y - 26
            star_y = wy + 14 + (si * 29) % 95
            sy = int(lerp(base_y, star_y, lift))
            col = (255, 224, 128) if lift < 0.5 else (255, 252, 232)
            streak = max(1, int((1.0 - lift) * 9))
            fill_rect(img, sx, sy, streak, 2 if lift < 0.4 else 1, col)
            if lift > 0.45 and (f + si) % 4 != 0:
                add_pixel_glow(img, sx, sy, 8, (255, 242, 186), strength=0.32 * lift)

        # Lower ground -> SPARKLING TURQUOISE OCEAN below horizon_y!
        water_col = (int(lerp(62, 28, ocean_a)), int(lerp(96, 148, ocean_a)), int(lerp(64, 162, ocean_a)))
        fill_rect(img, wx, horizon_y, ww, wy + wh - horizon_y, water_col)
        if ocean_a > 0.05:
            # Turquoise water shimmer bands
            for wy_s in range(horizon_y + 4, wy + wh - 4, 8):
                fill_rect(img, wx, wy_s, ww, 2, (48, 178, 186))
            for oi in range(26):
                ox = wx + int((oi * 29 - scroll * 0.45) % ww)
                oy = wy + 24 + int((oi * 19 + math.sin(f * 0.1 + oi) * 14) % 102)
                col_o = [(255, 228, 128), (255, 174, 96), (226, 252, 246)][oi % 3]
                fill_rect(img, ox, oy, 2, 2, col_o)
                add_pixel_glow(img, ox, oy, 12, col_o, strength=0.34 * ocean_a)
                ry = horizon_y + int((horizon_y - oy) * 0.45)
                if ry < wy + wh - 2:
                    fill_rect(img, ox - 3, ry, 7, 1, (255, 244, 192))
            fill_rect(img, wx, horizon_y + 2, ww, 3, (212, 232, 230))

        # Foreground warm natural mahogany/oak carriage wall framing the window!
        fill_rect(img, 0, 0, W, wy, (86, 52, 32))
        fill_rect(img, 0, wy + wh, W, H - (wy + wh), (78, 46, 28))
        fill_rect(img, 0, 0, wx, H, (96, 58, 36))
        fill_rect(img, wx + ww, 0, W - (wx + ww), H, (96, 58, 36))
        fill_rect(img, 0, wy - 8, W, 2, (212, 164, 78))
        fill_rect(img, 0, wy + wh + 6, W, 3, (212, 164, 78))
        for vx_p in range(12, wx - 6, 16):
            fill_rect(img, vx_p, 0, 2, H, (72, 42, 26))
        # Natural forest-green velvet curtains!
        fill_rect(img, wx, wy, 14, wh, (44, 88, 58))
        fill_rect(img, wx + 12, wy, 2, wh, (74, 128, 84))
        fill_rect(img, wx + ww - 14, wy, 14, wh, (44, 88, 58))
        fill_rect(img, wx + ww - 14, wy, 2, wh, (74, 128, 84))
        draw_rect_outline(img, wx - 4, wy - 4, ww + 8, wh + 8, (206, 158, 76), 4)
        draw_circle(img, 46, 52, 6, (255, 244, 196), outline=(212, 164, 78))
        add_pixel_glow(img, 46, 52, 34, (255, 208, 114), strength=0.32)
        draw_line(img, wx + 22, wy + 10, wx + 54, wy + 56, (186, 224, 236))

        boy_spr = boy_side_sprite('idle', phase=f * 0.1, lighting='warm', look_up=True, surprised=(t > 0.45))
        boy_big = scale_sprite(boy_spr, 3)
        blit_rgba(img, boy_big, 42, 128)
        add_pixel_glow(img, 128, 154, 48, (255, 224, 146), strength=0.18)

        apply_vignette_dither(img, strength=0.22)
        return img

    def _render_part_b_cosmic_wide(self, sub_f, total_b):
        t = sub_f / float(max(1, total_b - 1))
        img = new_canvas(W, H, (28, 134, 148))
        blit_rgb(img, self.cosmic_sky, 0, 0)

        # Warm crisp starlight twinkling in realistic evening azure sky
        for sx, sy, ph in self.stars:
            tw = 0.55 + 0.45 * math.sin(sub_f * 0.18 + ph * 14.0)
            if tw > 0.35:
                c = int(205 + 50 * tw)
                img[sy, sx] = (c, c, int(c * 0.92))

        # Golden sunrise glow warming the right horizon as the train approaches home!
        horizon_y = 168
        home_glow = ease_in_out(clamp((t - 0.25) / 0.75, 0.0, 1.0))
        add_pixel_glow(img, 428, horizon_y - 6, int(75 + home_glow * 70), (255, 198, 108), strength=0.30 + 0.40 * home_glow)

        # Distant LUSH GREEN hillside island + warm brown timber cottage & cherry blossom tree!
        if home_glow > 0.05:
            hx = int(lerp(464, 418, home_glow))
            draw_ellipse(img, hx + 18, horizon_y + 4, 58, 20, (54, 128, 62))
            draw_ellipse(img, hx + 14, horizon_y + 1, 46, 12, (88, 164, 72))
            fill_rect(img, hx + 8, horizon_y - 19, 16, 11, (164, 104, 62))
            draw_polygon(img, [(hx + 5, horizon_y - 19), (hx + 16, horizon_y - 27), (hx + 27, horizon_y - 19)], (196, 82, 52))
            fill_rect(img, hx + 14, horizon_y - 15, 4, 4, (255, 232, 138))
            draw_circle(img, hx + 32, horizon_y - 20, 9, (252, 186, 194))
            add_pixel_glow(img, hx + 16, horizon_y - 14, 32, (255, 214, 122), strength=0.42 * home_glow)

        # Stone & steel railway viaduct stretching across the sparkling TURQUOISE ocean!
        fill_rect(img, 0, horizon_y - 3, W, 4, (84, 78, 72))
        fill_rect(img, 0, horizon_y - 3, W, 1, (224, 236, 232))
        for px in range(int((-sub_f * 1.4) % 38), W, 38):
            fill_rect(img, px, horizon_y, 3, 14, (74, 72, 68))

        train_x = int(lerp(185, 368, ease_in_out(t)))
        draw_train_side(img, train_x, horizon_y - 3, wheel_phase=sub_f * 0.55, num_cars=3, warm_glow=True, scale=1)

        # Warm golden firefly/lantern memory orbs rising softly above the tracks!
        orb_cols = [(255, 226, 122), (255, 174, 96), (226, 254, 244)]
        for ox0, oy0, sp, ci in self.orbs:
            ox = int((ox0 - sub_f * 0.9 * sp + math.sin(sub_f * 0.08 + ox0) * 8) % W)
            oy = int((oy0 - sub_f * 0.55 * sp) % (horizon_y - 10))
            col = orb_cols[ci]
            r = 2 if ci == 0 and sp > 1.05 else 1
            fill_rect(img, ox, oy, r, r, (255, 252, 236))
            add_pixel_glow(img, ox, oy, 9 if r == 2 else 6, col, strength=0.34)

        # GORGEOUS SPARKLING TURQUOISE OCEAN REFLECTION below horizon_y!
        apply_wet_reflection(img, horizon_y, phase=sub_f * 0.14, darken=0.78, tint=(0.68, 1.06, 1.08), ripple_amp=2.6)
        # Subtle turquoise depth wash & sparkling white-gold wave crests
        water_roi = img[horizon_y:, :, :].astype(np.float32)
        turq = np.array([26.0, 148.0, 162.0], dtype=np.float32)[None, None, :]
        img[horizon_y:, :, :] = np.clip(water_roi * 0.68 + turq * 0.32, 0, 255).astype(np.uint8)

        for wi in range(28):
            wy = horizon_y + 4 + (wi * 11) % (H - horizon_y - 8)
            wx = int((wi * 47 - sub_f * 1.6) % W)
            fill_rect(img, wx, wy, 6 + (wi % 5) * 2, 1, (226, 252, 248) if wi % 2 == 0 else (255, 238, 178))

        apply_vignette_dither(img, strength=0.20)
        return img

    def render(self, f, n_frames):
        if f < 84:
            return self._render_part_a_window_morph(f)
        else:
            return self._render_part_b_cosmic_wide(f - 84, n_frames - 84)


# ==============================================================================
# SHOT 8 — THE FINAL DESTINATION (192 frames, 0:49–0:57)
# ==============================================================================

class Shot8FinalDestination:
    def __init__(self):
        # Vibrant natural sunlit golden-hour countryside (realistic blue sky -> warm peach/orange/gold sunset, ZERO purple!)
        self.bg = new_canvas(W, H, (72, 146, 58))
        sky = dither_gradient_v(W, 186, [
            (0.00, (66, 134, 202)),   # crisp realistic azure sky
            (0.24, (118, 174, 218)),  # light daylight cerulean
            (0.46, (242, 198, 138)),  # warm sunlit apricot
            (0.68, (252, 168, 86)),   # glowing sunset orange
            (0.86, (255, 218, 118)),  # warm liquid gold
            (1.00, (255, 248, 198)),  # radiant golden sunlight
        ])
        blit_rgb(self.bg, sky, 0, 0)

        # Blazing golden sun low over the green hills!
        self.sun_x, self.sun_y = 248, 134
        draw_circle(self.bg, self.sun_x, self.sun_y, 24, (255, 252, 224))
        add_pixel_glow(self.bg, self.sun_x, self.sun_y, 95, (255, 222, 128), strength=0.50)

        # Pure WHITE & sunlit golden-cream cumulus clouds (NO purple!)
        draw_pixel_cloud(self.bg, 92, 54, 58, 16, (255, 254, 248), (246, 236, 216), (206, 198, 186), seed=81)
        draw_pixel_cloud(self.bg, 356, 46, 68, 18, (255, 254, 248), (248, 238, 218), (210, 202, 190), seed=82)
        draw_pixel_cloud(self.bg, 224, 72, 46, 12, (255, 254, 246), (252, 238, 210), (218, 206, 188), seed=83)

        # Natural atmospheric blue-green & pine-green distant mountains (NO purple mountains!)
        for x in range(W):
            my1 = int(146 - math.sin(x * 0.013) * 18 - math.cos(x * 0.028) * 10)
            fill_rect(self.bg, x, my1, 1, 186 - my1, (86, 132, 134))
            my2 = int(162 - math.sin(x * 0.017 + 1.4) * 14 - math.cos(x * 0.035) * 6)
            fill_rect(self.bg, x, my2, 1, 196 - my2, (64, 124, 72))

        # VIBRANT LUSH SUNLIT GREEN HILLSIDE & MEADOW!
        fill_rect(self.bg, 0, 178, W, H - 178, (64, 142, 56))
        for x in range(W):
            hy = int(184 - max(0.0, (x - 180) / 300.0) * 26 - math.sin(x * 0.02) * 5)
            fill_rect(self.bg, x, hy, 1, H - hy, (82, 162, 62))
            fill_rect(self.bg, x, hy, 1, 5, (162, 208, 82))  # bright golden-sunlit grass crest!
        # Colorful meadow wildflowers across the green hillside!
        _draw_wildflowers(self.bg, 20, W - 20, 182, 212, count=48, seed=818)

        # Cozy honey-brown timber cottage & lush cherry blossom tree on the right sunlit hill!
        _draw_cottage(self.bg, 358, 188, scale=0.88)
        _draw_cherry_tree(self.bg, 326, 196, scale=0.92, seed=808)

        # Natural warm oak wooden split-rail fence
        for fx in range(208, W, 24):
            fill_rect(self.bg, fx, 194, 3, 22, (124, 78, 46))
        fill_rect(self.bg, 208, 199, W - 208, 2, (158, 106, 64))
        fill_rect(self.bg, 208, 207, W - 208, 2, (142, 92, 54))

        # Gravel track bed & warm weathered oak rural station platform!
        fill_rect(self.bg, 0, 214, 240, 14, (112, 98, 82))
        fill_rect(self.bg, 0, 214, 240, 2, (222, 204, 158))
        fill_rect(self.bg, 84, 222, 184, 48, (132, 86, 52))
        fill_rect(self.bg, 84, 222, 184, 4, (198, 144, 88))
        for px in range(88, 268, 14):
            fill_rect(self.bg, px, 226, 1, 44, (96, 60, 36))
        # Rustic wooden rural station sign ("HOME")
        fill_rect(self.bg, 246, 188, 3, 36, (108, 68, 42))
        fill_rect(self.bg, 226, 188, 42, 14, (246, 234, 204))
        draw_rect_outline(self.bg, 226, 188, 42, 14, (128, 84, 52))
        draw_pixel_text(self.bg, "HOME", 247, 192, (98, 62, 38), scale=1, center=True)

        # Sunlit warm sandy earth path leading to Grandfather & cottage
        draw_polygon(self.bg, [(244, 222), (W, 212), (W, H), (232, H)], (184, 142, 94))
        draw_polygon(self.bg, [(254, 224), (W, 216), (W, 250), (244, 246)], (214, 174, 118))

    def render(self, f, n_frames):
        img = self.bg.copy()

        # Soft white chimney smoke puffs rising gently from the cottage
        for ci in range(6):
            age = ((f * 0.4 + ci * 12) % 72) / 72.0
            sx = 424 + int(math.sin(age * 4 + ci) * 6 + age * 14)
            sy = 114 - int(age * 44)
            draw_circle(img, sx, sy, int(3 + age * 5), (255, 250, 240))

        arr_t = ease_out(clamp(f / 46.0, 0.0, 1.0))
        door_t = ease_in_out(clamp((f - 46) / 22.0, 0.0, 1.0))
        train_x = int(lerp(54, 208, arr_t))
        draw_train_side(img, train_x, 216, wheel_phase=arr_t * 14.0, num_cars=2, warm_glow=True, scale=1, door_open=door_t)

        gf_pose = 'wave' if f >= 110 else 'stand'
        gf_spr = grandfather_sprite(pose=gf_pose, phase=f * 0.14, lighting='sunset')
        draw_ellipse(img, 320, 232, 11, 3, (116, 86, 58))
        blit_rgba(img, gf_spr, 304, 184)

        if f >= 70:
            step_t = clamp((f - 70) / 36.0, 0.0, 1.0)
            boy_x = int(lerp(132, 188, ease_out(step_t)))
            boy_y = int(lerp(186, 192, clamp((f - 70) / 14.0, 0.0, 1.0)))
            b_pose = 'walk' if step_t < 0.96 else 'idle'
            recognized = f >= 134
            boy_spr = boy_side_sprite(
                pose=b_pose, phase=f * 0.24, lighting='sunset',
                surprised=recognized, wind=0.4
            )
            draw_ellipse(img, boy_x + 14, boy_y + 42, 10, 3, (96, 62, 38))
            blit_rgba(img, boy_spr, boy_x, boy_y)

        add_diagonal_shaft(img, self.sun_x, self.sun_y, 24, 340, 28, 128, (255, 232, 146), strength=0.20)
        add_diagonal_shaft(img, self.sun_x, self.sun_y, 150, 310, 24, 110, (255, 220, 132), strength=0.16)
        _draw_petals(img, f, count=52, slow_factor=0.85, seed=812)

        if f >= 118:
            zt = ease_in_out(clamp((f - 118) / 70.0, 0.0, 1.0))
            zoom = 1.0 + zt * 0.34
            cw = int(round(W / zoom))
            ch = int(round(H / zoom))
            cx0 = clamp(int(round(260 - cw * 0.5)), 0, W - cw)
            cy0 = clamp(int(round(192 - ch * 0.5)), 0, H - ch)
            crop = img[cy0:cy0 + ch, cx0:cx0 + cw]
            iy = np.linspace(0, ch - 1, H).astype(np.int32)
            ix = np.linspace(0, cw - 1, W).astype(np.int32)
            img = crop[iy][:, ix]

        apply_vignette_dither(img, strength=0.18)
        return img


# ==============================================================================
# SHOT 9 — THE REUNION (192 frames, 0:57–1:05)
# ==============================================================================

class Shot9TheReunion:
    def __init__(self):
        # Radiant panoramic azure-blue to warm golden-orange sunset sky (ZERO purple!)
        self.pw = 600
        self.sky = dither_gradient_v(self.pw, 196, [
            (0.00, (62, 130, 198)),   # clear azure upper sky
            (0.20, (114, 172, 218)),  # sunlit sky blue
            (0.42, (242, 196, 134)),  # warm golden peach
            (0.64, (252, 166, 84)),   # rich sunset orange
            (0.84, (255, 222, 124)),  # glowing golden sunlight
            (1.00, (255, 250, 206)),  # bright warm sun glow
        ])
        # Pure WHITE & warm golden-cream sunlit clouds!
        draw_pixel_cloud(self.sky, 110, 48, 72, 18, (255, 254, 248), (248, 238, 218), (210, 202, 190), seed=91)
        draw_pixel_cloud(self.sky, 310, 38, 86, 20, (255, 254, 248), (250, 240, 220), (212, 204, 192), seed=92)
        draw_pixel_cloud(self.sky, 505, 56, 68, 16, (255, 254, 248), (246, 236, 216), (208, 200, 188), seed=93)

        # Distant atmospheric teal-blue & lush forest-green mountains (ZERO purple!)
        self.far_mtn = new_layer(self.pw, H)
        for x in range(self.pw):
            my = int(152 - math.sin(x * 0.011) * 20 - math.cos(x * 0.025) * 9)
            fill_rect(self.far_mtn, x, my, 1, 200 - my, (84, 130, 132, 255))
            my2 = int(170 - math.sin(x * 0.015 + 1.0) * 14)
            fill_rect(self.far_mtn, x, my2, 1, 210 - my2, (62, 126, 70, 255))

        # Midground vibrant sunlit green meadow, wildflowers, honey-brown cottage, oak fence & blooming cherry tree!
        self.mid_w = 640
        self.mid_layer = new_layer(self.mid_w, H)
        fill_rect(self.mid_layer, 0, 188, self.mid_w, H - 188, (76, 154, 60, 255))
        fill_rect(self.mid_layer, 0, 186, self.mid_w, 5, (166, 214, 86, 255))
        fill_rect(self.mid_layer, 0, 218, self.mid_w, H - 218, (186, 144, 96, 255))
        fill_rect(self.mid_layer, 0, 218, self.mid_w, 4, (224, 184, 126, 255))

        # Scatter colorful meadow flowers along the grass strip!
        rng_f = np.random.default_rng(929)
        fcols = [(242, 82, 72, 255), (255, 218, 72, 255), (255, 252, 242, 255), (86, 168, 238, 255), (252, 148, 66, 255)]
        for fi in range(65):
            fx = int(rng_f.integers(8, self.mid_w - 8))
            fy = int(rng_f.integers(190, 215))
            fill_rect(self.mid_layer, fx, fy, 2, 2, fcols[fi % len(fcols)])

        # Natural oak wooden fence
        for fx in range(18, self.mid_w, 30):
            fill_rect(self.mid_layer, fx, 190, 4, 28, (124, 78, 46, 255))
        fill_rect(self.mid_layer, 0, 196, self.mid_w, 3, (164, 110, 66, 255))
        fill_rect(self.mid_layer, 0, 206, self.mid_w, 3, (146, 96, 56, 255))

        c_tmp = np.zeros((H, self.mid_w, 3), dtype=np.uint8)
        _draw_cottage(c_tmp, 438, 196, scale=1.08)
        _draw_cherry_tree(c_tmp, 376, 218, scale=1.45, seed=909)
        drawn = np.any(c_tmp > 0, axis=2)
        self.mid_layer[drawn, :3] = c_tmp[drawn]
        self.mid_layer[drawn, 3] = 255

    def render(self, f, n_frames):
        if f < 64:
            orbit_t = 0.0
            cam_pan = ease_in_out(f / 64.0) * 26.0
        elif f < 148:
            orbit_t = ease_in_out((f - 64) / 84.0)
            cam_pan = 26.0 + orbit_t * 88.0
        else:
            orbit_t = 1.0
            cam_pan = 114.0

        sky_ox = int(round(-cam_pan * 0.55))
        mtn_ox = int(round(-cam_pan * 0.78))
        mid_ox = int(round(-cam_pan * 1.15))

        img = new_canvas(W, H, (255, 232, 164))
        blit_rgb(img, self.sky, sky_ox, 0)

        sun_x = 292 + sky_ox
        sun_y = 136
        draw_circle(img, sun_x, sun_y, 30, (255, 252, 226))
        add_pixel_glow(img, sun_x, sun_y, 130, (255, 222, 128), strength=0.58)

        blit_rgba(img, self.far_mtn, mtn_ox, 0)
        blit_rgba(img, self.mid_layer, mid_ox, 0)

        anchor_x = int(round(310 - cam_pan * 0.65))
        ground_y = 248

        if f < 64:
            run_t = ease_in_out(f / 63.0)
            boy_x = int(lerp(24, anchor_x - 38, run_t))
            boy_spr = boy_side_sprite(pose='run', phase=f * 0.52, lighting='sunset', wind=1.4)
            boy_big = scale_sprite(boy_spr, 2)
            draw_ellipse(img, boy_x + 28, ground_y + 2, 18, 4, (124, 92, 62))
            blit_rgba(img, boy_big, boy_x, ground_y - 84)

            gf_pose = 'kneel' if f >= 24 else 'wave'
            gf_spr = grandfather_sprite(pose=gf_pose, phase=f * 0.14, lighting='sunset')
            gf_big = scale_sprite(gf_spr, 2)
            draw_ellipse(img, anchor_x + 26, ground_y + 2, 22, 5, (124, 92, 62))
            blit_rgba(img, gf_big, anchor_x - 4, ground_y - 96)
        else:
            add_pixel_glow(img, anchor_x + 6, ground_y - 46, 94, (255, 224, 132), strength=0.32)
            still_phase = f * 0.08 if f < 148 else 148 * 0.08 + (f - 148) * 0.02
            hug_spr = reunion_embrace_sprite(orbit_t=orbit_t, phase=still_phase)
            hug_big = scale_sprite(hug_spr, 2)
            draw_ellipse(img, anchor_x + 6, ground_y + 3, 30, 6, (118, 86, 58))
            blit_rgba(img, hug_big, anchor_x - 38, ground_y - 88)

        add_diagonal_shaft(img, sun_x, sun_y, 26, 420, 36, 165, (255, 232, 148), strength=0.22)
        add_diagonal_shaft(img, sun_x, sun_y, 152, 380, 32, 150, (255, 218, 132), strength=0.20)
        add_diagonal_shaft(img, sun_x, sun_y, 68, 340, 28, 120, (255, 240, 168), strength=0.16)

        fg_x = int(round(-cam_pan * 1.9)) + 72
        _draw_sakura_cluster(img, fg_x, 10, 62, 26, seed=941)
        _draw_sakura_cluster(img, fg_x + 48, 2, 46, 20, seed=942)

        petal_time = f if f < 148 else 148 + (f - 148) * 0.25
        _draw_petals(img, petal_time, count=115, slow_factor=1.0, seed=919)

        if f >= 120:
            bloom = ease_in_out(clamp((f - 120) / 55.0, 0.0, 1.0))
            add_pixel_glow(img, W // 2, H // 2 - 20, 220, (255, 224, 136), strength=0.12 * bloom)

        apply_vignette_dither(img, strength=0.16)
        return img


# ==============================================================================
# SHOT 10 — THE LAST TRAIN (120 frames, 1:05–1:10)
# ==============================================================================

class Shot10TheLastTrain:
    def __init__(self):
        # Quiet warm natural dark-walnut empty railway carriage!
        self.bg = new_canvas(W, H, (38, 24, 18))
        fill_rect(self.bg, 0, 0, W, 172, (62, 38, 26))
        for wx_p in range(16, W, 24):
            fill_rect(self.bg, wx_p, 0, 2, 162, (46, 28, 18))
        fill_rect(self.bg, 0, 12, W, 2, (164, 124, 62))
        fill_rect(self.bg, 0, 18, W, 1, (124, 92, 48))

        wx, wy, ww, wh = 132, 24, 216, 126
        fill_rect(self.bg, wx - 4, wy - 4, ww + 8, wh + 8, (76, 48, 32))
        # Natural evening twilight sky visible outside the empty carriage window
        out_sky = dither_gradient_v(ww, wh, [
            (0.0, (38, 70, 108)),
            (0.65, (64, 102, 134)),
            (1.0, (108, 122, 128)),
        ])
        blit_rgb(self.bg, out_sky, wx, wy)
        # Warm stone & brick station pillars outside
        fill_rect(self.bg, wx + 28, wy + 18, 12, wh - 18, (82, 54, 42))
        fill_rect(self.bg, wx + 168, wy + 18, 12, wh - 18, (82, 54, 42))
        fill_rect(self.bg, wx, wy + 94, ww, 32, (64, 58, 52))
        add_pixel_glow(self.bg, wx + 108, wy + 44, 24, (255, 224, 142), strength=0.22)
        draw_rect_outline(self.bg, wx - 2, wy - 2, ww + 4, wh + 4, (176, 134, 66), 2)
        # Forest-green velvet drapes
        fill_rect(self.bg, wx, wy, 14, wh, (36, 72, 48))
        fill_rect(self.bg, wx + 12, wy, 2, wh, (62, 108, 72))
        fill_rect(self.bg, wx + ww - 14, wy, 14, wh, (36, 72, 48))
        fill_rect(self.bg, wx + ww - 14, wy, 2, wh, (62, 108, 72))

        # Rich crimson-red plush tufted velvet seat!
        fill_rect(self.bg, 0, 158, W, 112, (56, 34, 24))
        fill_rect(self.bg, 78, 154, 324, 48, (118, 36, 36))
        fill_rect(self.bg, 84, 158, 312, 20, (146, 48, 44))
        for tx_u in range(114, 384, 42):
            fill_rect(self.bg, tx_u, 158, 1, 38, (88, 26, 26))
            fill_rect(self.bg, tx_u - 1, 174, 3, 2, (74, 20, 22))
        fill_rect(self.bg, 72, 198, 336, 36, (102, 30, 32))
        fill_rect(self.bg, 72, 198, 336, 4, (172, 66, 58))
        fill_rect(self.bg, 64, 174, 12, 62, (88, 52, 32))
        fill_rect(self.bg, 66, 174, 8, 4, (138, 88, 52))
        fill_rect(self.bg, 404, 174, 12, 62, (88, 52, 32))
        fill_rect(self.bg, 406, 174, 8, 4, (138, 88, 52))
        fill_rect(self.bg, 0, 234, W, 36, (48, 30, 20))
        fill_rect(self.bg, 0, 248, W, 2, (148, 112, 58))

        # Single vintage cream ticket resting softly on the empty velvet seat!
        self.t_w, self.t_h = 34, 16
        self.ticket = np.zeros((self.t_h, self.t_w, 3), dtype=np.uint8)
        self.ticket[:, :] = (244, 226, 184)
        draw_rect_outline(self.ticket, 0, 0, self.t_w, self.t_h, (176, 140, 86))
        fill_rect(self.ticket, 4, 4, 26, 2, (124, 92, 64))
        fill_rect(self.ticket, 6, 8, 18, 2, (186, 128, 62))
        fill_rect(self.ticket, 6, 11, 22, 1, (124, 92, 64))

    def render(self, f, n_frames):
        if f < 54:
            img = self.bg.copy()

            for ri in range(12):
                rx = 152 + (ri * 17) % 174
                ry = 28 + int((ri * 23 + f * 1.4) % 114)
                draw_line(img, rx, ry, rx, min(146, ry + 4), (168, 198, 218))

            # Warm golden-white shaft of light illuminating the empty seat & fading ticket
            add_diagonal_shaft(img, 186, 28, 68, 235, 44, 118, (255, 232, 174), strength=0.20)

            fade_vis = 1.0 - ease_in_out(clamp((f - 14) / 32.0, 0.0, 1.0))
            tx, ty = 223, 206
            if fade_vis > 0.01:
                b = bayer_tile(self.t_h, self.t_w)
                mask = fade_vis > b
                roi = img[ty:ty + self.t_h, tx:tx + self.t_w]
                roi[mask] = self.ticket[mask]
                add_pixel_glow(img, tx + 17, ty + 8, int(28 * fade_vis + 6), (255, 224, 136), strength=0.40 * fade_vis)

            if f >= 14:
                em_t = (f - 14) / 40.0
                for ei in range(14):
                    ex = tx + 2 + (ei * 7) % 30 + int(math.sin(f * 0.14 + ei) * 6)
                    ey = ty + 6 - int((f - 14) * (0.7 + (ei % 3) * 0.35) + (ei * 3) % 12)
                    if 40 < ey < H and em_t < 0.95:
                        col = (255, 240, 172) if ei % 2 == 0 else (255, 198, 108)
                        fill_rect(img, ex, ey, 1, 1, col)

            apply_vignette_dither(img, strength=0.32)
            if f >= 49:
                img = apply_fade(img, clamp((53 - f) / 4.0, 0.0, 1.0))
            return img

        sub_f = f - 54
        img = new_canvas(W, H, (0, 0, 0))

        title_a = ease_out(clamp((sub_f - 5) / 18.0, 0.0, 1.0))
        sub_a = ease_out(clamp((sub_f - 20) / 18.0, 0.0, 1.0))

        if title_a > 0.01:
            add_pixel_glow(img, W // 2, 114, 150, (124, 96, 62), strength=0.22 * title_a)
            top_c = (int(255 * title_a), int(244 * title_a), int(214 * title_a))
            bot_c = (int(228 * title_a), int(186 * title_a), int(112 * title_a))
            shd_c = (int(56 * title_a), int(38 * title_a), int(28 * title_a))

            draw_ornate_title(img, "THE LAST TRAIN", W // 2, 86, top_c, bot_c, shd_c, scale=2, spacing=2)
            draw_ornate_title(img, "TO NOWHERE", W // 2, 114, top_c, bot_c, shd_c, scale=2, spacing=2)

            bar_w = int(round(132 * title_a))
            fill_rect(img, W // 2 - bar_w // 2, 144, bar_w, 1, (int(164 * title_a), int(128 * title_a), int(76 * title_a)))
            if title_a > 0.5:
                fill_rect(img, W // 2 - 1, 143, 3, 3, (int(255 * title_a), int(226 * title_a), int(146 * title_a)))

        if sub_a > 0.01:
            tag_c = (int(218 * sub_a), int(208 * sub_a), int(192 * sub_a))
            draw_pixel_text(img, '"SOME JOURNEYS TAKE US HOME."', W // 2, 158, tag_c, scale=1, spacing=1, center=True)

        if sub_f >= 8:
            for si in range(8):
                sx = int((90 + si * 48 + math.sin(sub_f * 0.06 + si) * 12) % W)
                sy = int(60 + (si * 29 + sub_f * 0.3) % 150)
                v = int(110 * title_a * (0.5 + 0.5 * math.sin(sub_f * 0.12 + si * 2)))
                if v > 15:
                    img[sy, sx] = (v, int(v * 0.85), int(v * 0.55))

        return img
