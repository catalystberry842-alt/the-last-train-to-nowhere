"""
scenes_part1.py — Physics-Driven, Articulated Pixel-Art Shots 1 through 5
Preserves exact storyline, 10-shot sequence, frame counts, and rich natural color palettes,
upgraded with real fixed-timestep simulation (physics_sim.py) and articulated 2-bone
character performances (rig_animator.py).
"""

import math
import numpy as np
from pixel_core import (
    W, H, new_canvas, new_layer, dither_gradient_v, blit_rgba, blit_rgb,
    fill_rect, draw_rect_outline, draw_line, draw_circle, draw_ellipse,
    draw_polygon, add_pixel_glow, add_light_cone, add_diagonal_shaft,
    apply_wet_reflection, apply_vignette_dither, apply_fade,
    draw_brick_wall, draw_pixel_cloud, draw_dither_puff, draw_pixel_text,
    ease_in_out, ease_out, ease_in, lerp, clamp
)
from sprites import draw_vintage_ticket_closeup
from physics_sim import (
    WindField, VerletChain, TrainPhysicsBody,
    BallisticSparkSystem, SteamPlumeSystem, RainAndRippleSystem
)
from rig_animator import RenRig, RenBackRig

DT = 1.0 / 24.0


def _render_rain_system(img, rain_sys, col_far=(138, 152, 162), col_near=(218, 226, 232),
                        ripple_col=(188, 212, 224)):
    """Render ballistic gravity rain droplets, impact splash crowns, and expanding water ripples."""
    # Expanding concentric puddle ripples (blended gently with wet surface!)
    for rx, ry, rad, max_r, age, life in rain_sys.ripples:
        a = (1.0 - (age / max(1e-6, life))) * 0.58
        ir = int(round(rad))
        iry = max(1, int(round(rad * 0.32)))
        if ir >= 2 and a > 0.08:
            steps = max(10, ir * 3)
            for k in range(steps):
                ang = (k / float(steps)) * 6.283185
                px = int(round(rx + math.cos(ang) * ir))
                py = int(round(ry + math.sin(ang) * iry))
                if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]:
                    bg = img[py, px]
                    img[py, px] = (
                        int(bg[0] * (1.0 - a) + ripple_col[0] * a),
                        int(bg[1] * (1.0 - a) + ripple_col[1] * a),
                        int(bg[2] * (1.0 - a) + ripple_col[2] * a),
                    )

    # Ballistic droplets (streak length proportional to actual fall velocity!)
    for x, y, vx, vy, d, _imp in rain_sys.drops:
        dx = vx * 0.022
        dy = vy * 0.024
        col = col_near if d > 0.68 else col_far
        draw_line(img, x, y, x + dx, y + dy, col)

    # Multi-frame surface impact splash crowns!
    for sx, sy, age, life in rain_sys.splashes:
        frac = age / max(1e-6, life)
        spread = int(round(1 + frac * 4.5))
        lift = int(round(math.sin(frac * math.pi) * 3.5))
        col = col_near if frac < 0.55 else col_far
        ix, iy = int(round(sx)), int(round(sy))
        if 0 <= ix < img.shape[1] and 0 <= iy < img.shape[0]:
            fill_rect(img, ix - spread, iy - lift, 1, 1, col)
            fill_rect(img, ix + spread, iy - lift, 1, 1, col)
            if frac < 0.45:
                fill_rect(img, ix, iy - lift - 1, 1, 1, col_near)


def _draw_verlet_ivy(img, chain, cam_ox=0.0, cam_oy=0.0,
                     palette=((32, 94, 44), (58, 142, 60), (108, 186, 84))):
    """Render a live wind-swaying VerletChain ivy vine with crisp pixel leaf clusters."""
    for i in range(chain.n - 1):
        x0, y0 = chain.x[i] - cam_ox, chain.y[i] - cam_oy
        x1, y1 = chain.x[i + 1] - cam_ox, chain.y[i + 1] - cam_oy
        draw_line(img, x0, y0, x1, y1, palette[0])
        side = -1 if (i % 2 == 0) else 1
        lx = int(round((x0 + x1) * 0.5)) + side * 2
        ly = int(round((y0 + y1) * 0.5))
        fill_rect(img, lx, ly, 2, 2, palette[1] if i % 3 != 0 else palette[2])
        fill_rect(img, lx + side, ly + 1, 1, 1, palette[0])


# ==============================================================================
# SHOT 1 — THE FORGOTTEN CITY (168 frames, 0:00–0:07)
# ==============================================================================

class Shot1ForgottenCity:
    def __init__(self):
        self.sky = dither_gradient_v(W, H, [
            (0.00, (34, 62, 98)),
            (0.28, (54, 92, 132)),
            (0.55, (92, 124, 146)),
            (0.76, (148, 132, 114)),
            (1.00, (62, 54, 48)),
        ])
        draw_pixel_cloud(self.sky, 95, 42, 65, 16, (238, 236, 230), (192, 198, 204), (124, 138, 152), seed=11)
        draw_pixel_cloud(self.sky, 310, 34, 82, 18, (242, 240, 234), (196, 202, 208), (128, 142, 156), seed=12)
        draw_pixel_cloud(self.sky, 435, 56, 54, 14, (234, 232, 224), (186, 192, 198), (118, 132, 146), seed=13)

        # Far skyline in natural slate-stone & terracotta
        self.far_w = 640
        self.far_layer = new_layer(self.far_w, H)
        rng = np.random.default_rng(101)
        far_palettes = [
            ((74, 68, 64), (104, 96, 88)),
            ((86, 66, 58), (118, 92, 78)),
            ((66, 72, 74), (94, 102, 102)),
        ]
        x = 0
        while x < self.far_w:
            bw = int(rng.integers(22, 46))
            bh = int(rng.integers(68, 142))
            by = 192 - bh
            base_c, rim_c = far_palettes[int(rng.integers(0, len(far_palettes)))]
            self.far_layer[by:196, x:min(self.far_w, x + bw), :3] = base_c
            self.far_layer[by:196, x:min(self.far_w, x + bw), 3] = 255
            self.far_layer[by:by + 2, x:min(self.far_w, x + bw), :3] = rim_c
            for wy in range(by + 6, 184, 6):
                for wx in range(x + 3, min(self.far_w - 2, x + bw - 3), 5):
                    if rng.random() < 0.28:
                        c = (246, 202, 114) if rng.random() < 0.78 else (238, 228, 196)
                        self.far_layer[wy:wy + 2, wx:wx + 2, :3] = c
            if rng.random() < 0.45:
                ax = min(self.far_w - 2, x + bw // 2)
                self.far_layer[max(0, by - 16):by, ax:ax + 1, :3] = (82, 78, 74)
                self.far_layer[max(0, by - 16):by, ax:ax + 1, 3] = 255
            x += bw - int(rng.integers(2, 7))

        # Copper-roofed Sandstone Clocktower
        self.clock_x, self.clock_y = 468, 58
        fill_rect(self.far_layer, self.clock_x - 16, self.clock_y, 32, 138, (112, 88, 68, 255))
        fill_rect(self.far_layer, self.clock_x - 14, self.clock_y + 2, 28, 134, (138, 108, 82, 255))
        draw_polygon(self.far_layer, [
            (self.clock_x - 19, self.clock_y), (self.clock_x, self.clock_y - 24), (self.clock_x + 19, self.clock_y)
        ], (64, 102, 86, 255))
        draw_circle(self.far_layer, self.clock_x, self.clock_y + 18, 10, (248, 230, 174, 255), outline=(88, 64, 46, 255))
        draw_circle(self.far_layer, self.clock_x, self.clock_y + 18, 8, (255, 246, 212, 255))

        # Midground City Buildings
        self.mid_w = 760
        self.mid_layer = new_layer(self.mid_w, H)
        self.neon_signs = []
        rng2 = np.random.default_rng(202)
        bldg_palettes = [
            ((118, 68, 54), (94, 52, 42), (148, 92, 72), (64, 34, 28)),
            ((114, 92, 72), (90, 72, 56), (146, 122, 96), (62, 48, 38)),
            ((128, 114, 94), (102, 90, 74), (162, 146, 120), (70, 62, 50)),
            ((86, 82, 74), (66, 64, 58), (114, 110, 98), (46, 44, 40)),
            ((98, 74, 56), (76, 56, 42), (128, 98, 74), (54, 38, 30)),
        ]
        buildings = [
            (0, 58, 126), (54, 48, 148), (98, 66, 104), (160, 54, 156),
            (218, 44, 118), (266, 68, 136), (344, 52, 112), (402, 48, 140),
            (462, 62, 102), (534, 58, 144), (596, 64, 124), (664, 88, 138),
        ]
        for bi, (bx, bw, bh) in enumerate(buildings):
            by = 212 - bh
            c_mid, c_dark, c_hi, c_shd = bldg_palettes[bi % len(bldg_palettes)]
            fill_rect(self.mid_layer, bx, by, bw, bh, (*c_dark, 255))
            fill_rect(self.mid_layer, bx + 2, by + 2, bw - 4, bh - 2, (*c_mid, 255))
            fill_rect(self.mid_layer, bx, by, 2, bh, (*c_hi, 255))
            fill_rect(self.mid_layer, bx + bw - 3, by, 3, bh, (*c_shd, 255))
            fill_rect(self.mid_layer, bx - 2, by, bw + 4, 3, (*c_hi, 255))
            if rng2.random() < 0.65:
                fill_rect(self.mid_layer, bx + 8, by - 7, 12, 7, (88, 86, 80, 255))
                fill_rect(self.mid_layer, bx + 9, by - 6, 10, 2, (128, 124, 116, 255))
            if rng2.random() < 0.45:
                wx = bx + bw - 20
                fill_rect(self.mid_layer, wx + 2, by - 6, 2, 6, (68, 48, 36, 255))
                fill_rect(self.mid_layer, wx + 10, by - 6, 2, 6, (68, 48, 36, 255))
                fill_rect(self.mid_layer, wx, by - 16, 14, 10, (112, 78, 52, 255))
                draw_polygon(self.mid_layer, [(wx - 1, by - 16), (wx + 7, by - 21), (wx + 15, by - 16)], (76, 98, 78, 255))
            for wy in range(by + 10, 198, 11):
                for wx in range(bx + 6, bx + bw - 9, 10):
                    r = rng2.random()
                    if r < 0.38:
                        fill_rect(self.mid_layer, wx, wy, 6, 7, (64, 44, 34, 255))
                        fill_rect(self.mid_layer, wx + 1, wy + 1, 4, 5, (252, 204, 106, 255))
                        fill_rect(self.mid_layer, wx + 1, wy + 1, 2, 2, (255, 242, 186, 255))
                    elif r < 0.48:
                        fill_rect(self.mid_layer, wx, wy, 6, 7, (56, 48, 44, 255))
                        fill_rect(self.mid_layer, wx + 1, wy + 1, 4, 5, (238, 152, 82, 255))
                    else:
                        fill_rect(self.mid_layer, wx, wy, 6, 7, (44, 54, 64, 255))
                        fill_rect(self.mid_layer, wx + 1, wy + 1, 4, 1, (108, 134, 152, 255))
            if rng2.random() < 0.65:
                nx = bx + bw - 2
                ny = by + int(rng2.integers(14, max(16, bh - 44)))
                nh = int(rng2.integers(24, 42))
                ncol = [(248, 184, 76), (236, 118, 62), (242, 224, 168)][int(rng2.integers(0, 3))]
                fill_rect(self.mid_layer, nx - 1, ny - 1, 9, nh + 2, (52, 36, 28, 255))
                fill_rect(self.mid_layer, nx, ny, 7, nh, (*ncol, 255))
                for gy in range(ny + 3, ny + nh - 3, 5):
                    fill_rect(self.mid_layer, nx + 1, gy, 5, 2, (255, 252, 240, 255))
                self.neon_signs.append((nx + 3, ny + nh // 2, ncol))

        # Sandstone Railway Viaduct + Live Wind-Swaying Verlet Ivy Vines!
        self.viaduct_w = 880
        self.viaduct = new_layer(self.viaduct_w, H)
        for vx in range(0, self.viaduct_w):
            vy = int(208 + math.sin(vx * 0.006) * 6 - (vx / float(self.viaduct_w)) * 18)
            fill_rect(self.viaduct, vx, vy, 1, 9, (92, 78, 66, 255))
            fill_rect(self.viaduct, vx, vy, 1, 2, (168, 156, 138, 255))
            fill_rect(self.viaduct, vx, vy + 9, 1, 3, (56, 46, 38, 255))
            if vx % 14 == 0:
                fill_rect(self.viaduct, vx, vy - 7, 2, 7, (68, 56, 46, 255))
            if vx % 2 == 0:
                fill_rect(self.viaduct, vx, vy - 6, 2, 1, (98, 86, 72, 255))

        self.ivy_chains = []
        for px in range(28, self.viaduct_w, 72):
            py = int(208 + math.sin(px * 0.006) * 6 - (px / float(self.viaduct_w)) * 18)
            fill_rect(self.viaduct, px, py + 10, 14, H - (py + 10), (78, 66, 56, 255))
            fill_rect(self.viaduct, px + 1, py + 10, 3, H - (py + 10), (112, 98, 84, 255))
            ch = VerletChain(px + 5, py + 11, n_nodes=7, seg_len=4.2, gravity=140.0, drag=0.92, wind_scale=0.35)
            ch.reset(px + 5, py + 11, dir_x=0.0)
            self.ivy_chains.append((px + 5, py + 11, ch))

        for px in range(85, self.viaduct_w, 130):
            py = int(208 + math.sin(px * 0.006) * 6 - (px / float(self.viaduct_w)) * 18)
            fill_rect(self.viaduct, px, py - 42, 3, 42, (82, 58, 42, 255))
            fill_rect(self.viaduct, px - 8, py - 36, 19, 2, (98, 72, 52, 255))

        self.sig_vx = 686
        self.sig_vy = int(208 + math.sin(self.sig_vx * 0.006) * 6 - (self.sig_vx / float(self.viaduct_w)) * 18) - 34
        fill_rect(self.viaduct, self.sig_vx - 1, self.sig_vy, 3, 35, (64, 62, 58, 255))
        fill_rect(self.viaduct, self.sig_vx - 5, self.sig_vy - 10, 11, 16, (44, 42, 40, 255))
        draw_rect_outline(self.viaduct, self.sig_vx - 5, self.sig_vy - 10, 11, 16, (124, 120, 112, 255))

        # Live physics simulations for Shot 1
        self.wind = WindField(base_vx=-28.0, gust_amp=22.0, freq=0.6, seed=11)
        self.rain = RainAndRippleSystem(W, H, count=165, seed=101)
        self._last_f = -1

    def _sim_to(self, f):
        if f <= self._last_f:
            self.rain = RainAndRippleSystem(W, H, count=165, seed=101)
            for ax, ay, ch in self.ivy_chains:
                ch.reset(ax, ay, dir_x=0.0)
            self._last_f = -1
        for k in range(self._last_f + 1, f + 1):
            t_s = k * DT
            self.rain.step(DT, wind_field=self.wind, t=t_s, puddle_rects=[(0, 214, W, H)])
            for ax, ay, ch in self.ivy_chains:
                ch.step(ax, ay, DT, wind_field=self.wind, t=t_s)
        self._last_f = f

    def render(self, f, n_frames):
        self._sim_to(f)
        t = f / float(max(1, n_frames - 1))
        cam_p = ease_in_out(t)
        img = self.sky.copy()

        add_pixel_glow(img, 84 - int(cam_p * 12), 48, 52, (218, 224, 220), strength=0.22)

        far_ox = int(round(-cam_p * 135))
        blit_rgba(img, self.far_layer, far_ox, 0)

        cx = self.clock_x + far_ox
        cy = self.clock_y + 18
        if 0 <= cx < W:
            # Mechanical clock minute hand snaps crisply into 12:00 at f=118 with tiny mechanical bounce!
            if f < 116:
                mt = clamp(f / 116.0, 0.0, 1.0) * 0.85
            elif f < 120:
                mt = lerp(0.85, 1.03, (f - 116) / 4.0)
            else:
                mt = 1.0 + math.sin((f - 120) * 1.4) * 0.03 * math.exp(-(f - 120) * 0.35)
            min_ang = math.radians(-90 - (1.0 - mt) * 18.0)
            hr_ang = math.radians(-90 - (1.0 - clamp(mt, 0, 1)) * 2.0)
            draw_line(img, cx, cy, cx + math.cos(min_ang) * 7, cy + math.sin(min_ang) * 7, (44, 30, 22))
            draw_line(img, cx, cy, cx + math.cos(hr_ang) * 5, cy + math.sin(hr_ang) * 5, (44, 30, 22))
            pulse = 0.32 + (0.45 * math.exp(-((f - 118) / 14.0) ** 2) if f >= 112 else 0.0)
            add_pixel_glow(img, cx, cy, 26, (255, 224, 136), strength=pulse)

        mid_ox = int(round(-cam_p * 255))
        blit_rgba(img, self.mid_layer, mid_ox, 0)
        for nx, ny, ncol in self.neon_signs:
            sx = nx + mid_ox
            if -30 <= sx < W + 30:
                flick = 0.88 + 0.12 * math.sin(f * 0.4 + nx)
                add_pixel_glow(img, sx, ny, 24, ncol, strength=0.26 * flick)

        apply_wet_reflection(img, 212, phase=f * 0.16, darken=0.58, tint=(0.98, 0.96, 0.94), ripple_amp=2.4)
        add_light_cone(img, W // 2, 185, W * 1.4, W // 2, 232, W * 1.6, (164, 152, 136), strength=0.16)

        via_ox = int(round(-cam_p * 330))
        blit_rgba(img, self.viaduct, via_ox, 0)
        # Render live wind-swaying Verlet ivy vines!
        for _ax, _ay, ch in self.ivy_chains:
            if -20 <= ch.x[0] + via_ox < W + 20:
                _draw_verlet_ivy(img, ch, cam_ox=-via_ox)

        sx = self.sig_vx + via_ox
        sy = self.sig_vy - 4
        if 0 <= sx < W:
            if f >= 132:
                ramp = clamp((f - 132) / 6.0, 0.0, 1.0)
                draw_circle(img, sx, sy, 3, (242, 46, 46))
                fill_rect(img, sx - 1, sy - 1, 2, 2, (255, 216, 206))
                add_pixel_glow(img, sx, sy, int(42 * ramp + 10), (246, 56, 44), strength=0.78 * ramp)
                add_pixel_glow(img, sx, sy, int(18 * ramp + 6), (255, 178, 132), strength=0.50 * ramp)
            else:
                draw_circle(img, sx, sy, 2, (62, 34, 30))

        _render_rain_system(img, self.rain)
        apply_vignette_dither(img, strength=0.22)

        if f < 22:
            img = apply_fade(img, ease_out(f / 22.0))
        return img


# ==============================================================================
# SHOT 2 — THE TICKET (144 frames, 0:07–0:13)
# Complete physical interaction: Ren reaches -> lifts box lid -> reacts -> lifts ticket!
# ==============================================================================

class Shot2TheTicket:
    def __init__(self):
        self.room = new_canvas(W, H, (86, 68, 52))
        for x in range(0, W, 12):
            fill_rect(self.room, x, 0, 1, 185, (74, 58, 44))
        fill_rect(self.room, 0, 155, W, 32, (98, 62, 40))
        fill_rect(self.room, 0, 154, W, 2, (138, 92, 58))

        wx, wy, ww, wh = 28, 22, 118, 126
        fill_rect(self.room, wx - 5, wy - 5, ww + 10, wh + 10, (108, 68, 44))
        win_sky = dither_gradient_v(ww, wh, [
            (0.0, (44, 84, 128)), (0.55, (78, 124, 162)), (1.0, (148, 146, 134)),
        ])
        blit_rgb(self.room, win_sky, wx, wy)
        draw_pixel_cloud(self.room, wx + 66, wy + 28, 28, 8, (242, 240, 234), (206, 210, 214), (154, 166, 178), seed=21)
        for bx, bh in [(32, 48), (54, 68), (82, 42), (104, 74), (126, 52)]:
            fill_rect(self.room, bx, wy + wh - bh, 20, bh, (82, 62, 50))
            fill_rect(self.room, bx + 4, wy + wh - bh + 8, 3, 4, (252, 206, 112))
            fill_rect(self.room, bx + 11, wy + wh - bh + 18, 3, 4, (246, 178, 96))
        fill_rect(self.room, wx + ww // 2 - 2, wy, 4, wh, (96, 60, 38))
        fill_rect(self.room, wx, wy + wh // 2 - 2, ww, 4, (96, 60, 38))
        fill_rect(self.room, wx - 8, wy + wh + 2, ww + 16, 7, (124, 80, 50))

        fill_rect(self.room, 184, 42, 44, 52, (112, 72, 44))
        fill_rect(self.room, 188, 46, 36, 44, (218, 192, 152))
        fill_rect(self.room, 198, 60, 8, 26, (116, 86, 62))
        fill_rect(self.room, 209, 70, 6, 16, (116, 86, 62))
        fill_rect(self.room, 254, 62, 92, 5, (116, 76, 46))
        for bxi, (bw_b, bh_b, bcol) in enumerate([(8, 20, (164, 58, 48)), (7, 17, (56, 112, 74)), (9, 22, (186, 128, 56)), (7, 16, (72, 114, 146))]):
            fill_rect(self.room, 260 + bxi * 10, 62 - bh_b, bw_b, bh_b, bcol)
        fill_rect(self.room, 314, 53, 22, 9, (46, 82, 58))
        fill_rect(self.room, 326, 48, 8, 6, (152, 62, 46))
        fill_rect(self.room, 316, 49, 4, 5, (52, 46, 42))

        fill_rect(self.room, 18, 16, 14, 144, (52, 92, 64))
        fill_rect(self.room, 144, 16, 14, 144, (52, 92, 64))
        fill_rect(self.room, 28, 16, 2, 144, (84, 132, 92))
        fill_rect(self.room, 144, 16, 2, 144, (84, 132, 92))

        fill_rect(self.room, 386, 176, 38, 6, (146, 102, 56))
        fill_rect(self.room, 403, 120, 4, 56, (182, 136, 68))
        draw_polygon(self.room, [(378, 120), (390, 92), (420, 92), (432, 120)], (228, 164, 78))
        fill_rect(self.room, 380, 119, 50, 4, (255, 242, 182))

        fill_rect(self.room, 0, 182, W, 88, (108, 68, 42))
        fill_rect(self.room, 0, 182, W, 4, (152, 102, 64))
        for gx in range(0, W, 28):
            fill_rect(self.room, gx, 192, 18, 1, (86, 52, 32))
            fill_rect(self.room, gx + 10, 214, 22, 1, (86, 52, 32))

        fill_rect(self.room, 18, 162, 58, 12, (154, 58, 48))
        fill_rect(self.room, 22, 152, 50, 10, (54, 106, 74))
        fill_rect(self.room, 26, 174, 54, 10, (176, 124, 62))

        self.macro_bg = dither_gradient_v(W, H, [
            (0.0, (66, 44, 30)), (0.35, (88, 58, 38)),
            (0.70, (106, 70, 46)), (1.0, (62, 40, 26)),
        ])
        for y_grain in range(18, H, 16):
            fill_rect(self.macro_bg, 0, y_grain, W, 2, (74, 48, 32))

        self._init_sim()

    def _init_sim(self):
        # Articulated Ren standing beside the desk, reaching out to physically open the box & pick up the ticket!
        self.ren = RenRig(x=291.0, ground_y=196.0, scale=1.9, facing=-1, lighting='warm')
        # Gravity-driven window glass raindrops
        rng = np.random.default_rng(209)
        self.glass_drops = [[float(rng.uniform(34, 140)), float(rng.uniform(26, 140)), float(rng.uniform(12, 36))] for _ in range(18)]
        self._last_f = -1

    def _sim_to(self, f):
        if f <= self._last_f:
            self._init_sim()
        bx, by = 166.0, 180.0
        for k in range(self._last_f + 1, min(60, f + 1)):
            # Step window glass droplets downward with intermittent surface-tension sticking!
            for gd in self.glass_drops:
                if math.sin(k * 0.25 + gd[0]) > -0.2:
                    gd[1] += gd[2] * DT
                if gd[1] > 144:
                    gd[1] = 26.0

            # Complete Physical Box-Opening & Ticket-Picking Performance!
            if k < 12:
                # Anticipation: lean toward box, reach hand toward clasp
                u = ease_in_out(k / 12.0)
                self.ren.body.lean = lerp(0.0, 0.24, u)
                self.ren.head_pitch = lerp(0.0, -0.65, u)
                self.ren.arm_ik_target = (lerp(288.0, bx + 98.0, u), lerp(164.0, by - 4.0, u))
            elif k < 34:
                # Physically lift hinged lid upward along circular arc!
                u = ease_in_out((k - 12) / 22.0)
                lid_y = by - (10.0 + u * 26.0)
                self.ren.body.lean = lerp(0.24, 0.14, u)
                self.ren.head_pitch = -0.65
                self.ren.arm_ik_target = (bx + 98.0 - u * 8.0, lid_y + 4.0)
                self.ren.surprised = clamp((u - 0.5) * 1.6, 0.0, 0.8)
            elif k < 46:
                # Reaction pause + reach inside box toward glowing ticket!
                u = ease_in_out((k - 34) / 12.0)
                self.ren.body.lean = lerp(0.14, 0.26, u)
                self.ren.head_pitch = -0.75
                self.ren.arm_ik_target = (lerp(bx + 90.0, bx + 84.0, u), lerp(by - 32.0, by + 2.0, u))
                self.ren.surprised = 0.85
            else:
                # Grip & lift the glowing ticket gently upward out of the keepsake box!
                u = ease_in_out((k - 46) / 13.0)
                self.ren.body.lean = lerp(0.26, 0.08, u)
                self.ren.head_pitch = lerp(-0.75, -0.25, u)
                self.ren.arm_ik_target = (lerp(bx + 84.0, 262.0, u), lerp(by + 2.0, 148.0, u))
                self.ren.surprised = 0.85

            self.ren.step(DT, target_vx=0.0, wind_field=None)
        self._last_f = f

    def render(self, f, n_frames):
        self._sim_to(f)
        if f < 60:
            t = f / 59.0
            img = self.room.copy()

            # Window glass raindrops sliding naturally under gravity
            for gx, gy, _sp in self.glass_drops:
                draw_line(img, gx, gy, gx, min(145, gy + 5), (186, 206, 222))
                fill_rect(img, gx, min(145, gy + 5), 2, 2, (226, 238, 246))

            # Wooden Keepsake Box resting on desk
            bx, by, bw, bh = 166, 180, 110, 44
            fill_rect(img, bx + 4, by + bh, bw, 5, (64, 38, 24))
            fill_rect(img, bx, by, bw, bh, (132, 82, 46))
            draw_rect_outline(img, bx, by, bw, bh, (74, 44, 24), 2)
            fill_rect(img, bx + 4, by + 4, bw - 8, bh - 8, (104, 62, 36))
            for cx_b, cy_b in [(bx + 2, by + 2), (bx + bw - 6, by + 2), (bx + 2, by + bh - 6), (bx + bw - 6, by + bh - 6)]:
                fill_rect(img, cx_b, cy_b, 4, 4, (222, 176, 84))
            fill_rect(img, bx + bw // 2 - 6, by + 16, 12, 8, (236, 192, 96))
            fill_rect(img, bx + bw // 2 - 2, by + 19, 4, 3, (78, 48, 28))

            # Lid opens strictly synchronized with Ren's lifting hand (f = 12..34)!
            open_t = ease_in_out(clamp((f - 12) / 22.0, 0.0, 1.0))
            lid_h = int(round(10 + open_t * 26))
            fill_rect(img, bx - 2, by - lid_h, bw + 4, lid_h, (148, 94, 54))
            draw_rect_outline(img, bx - 2, by - lid_h, bw + 4, lid_h, (76, 46, 26), 2)
            fill_rect(img, bx + 4, by - lid_h + 4, bw - 8, max(2, lid_h - 8), (112, 68, 40))

            if open_t > 0.22:
                fill_rect(img, bx + 6, by - 6, bw - 12, 16, (124, 42, 42))
                fill_rect(img, bx + 12, by - 4, 24, 16, (238, 214, 174))
                fill_rect(img, bx + 14, by - 2, 20, 12, (142, 110, 78))
                fill_rect(img, bx + 20, by - 7, 22, 14, (246, 226, 188))
                fill_rect(img, bx + 22, by - 5, 18, 10, (126, 98, 70))
                draw_circle(img, bx + 56, by + 2, 8, (214, 168, 78), outline=(112, 78, 34))
                draw_circle(img, bx + 56, by + 2, 6, (248, 238, 206))
                draw_line(img, bx + 53, by + 4, bx + 59, by - 1, (206, 52, 44))

                # Ticket sits inside box until f=46, then lifts cleanly in Ren's hand!
                lift_u = ease_in_out(clamp((f - 46) / 13.0, 0.0, 1.0))
                tx_t = int(lerp(bx + 72, 248, lift_u))
                ty_t = int(lerp(by - 4, 142, lift_u))
                glow_pulse = 0.55 + 0.35 * math.sin(f * 0.22)
                fill_rect(img, tx_t, ty_t, 28, 14, (254, 240, 194))
                draw_rect_outline(img, tx_t, ty_t, 28, 14, (192, 146, 76))
                add_pixel_glow(img, tx_t + 14, ty_t + 7, 38, (255, 224, 128), strength=0.58 * glow_pulse * open_t)
                for mi in range(7):
                    mx = tx_t + 2 + int(math.sin(f * 0.14 + mi * 1.7) * 14) + (mi * 3)
                    my = ty_t - int((f * 0.6 + mi * 8) % 34)
                    fill_rect(img, mx, my, 2, 2, (255, 244, 184))

            # Draw articulated Ren performing the physical reach & lift!
            self.ren.draw(img)

            add_light_cone(img, 404, 122, 46, 324, 260, 270, (255, 208, 112), strength=0.30)
            add_pixel_glow(img, 404, 122, 56, (255, 230, 146), strength=0.38)
            add_diagonal_shaft(img, 48, 42, 32, 220, 62, 110, (176, 208, 232), strength=0.14)

            zoom = 1.0 + ease_in_out(t) * 0.15
            if zoom > 1.005:
                cw = int(round(W / zoom))
                ch = int(round(H / zoom))
                cx0 = clamp(int(round(244 - cw * 0.5)), 0, W - cw)
                cy0 = clamp(int(round(164 - ch * 0.5)), 0, H - ch)
                crop = img[cy0:cy0 + ch, cx0:cx0 + cw]
                iy = np.linspace(0, ch - 1, H).astype(np.int32)
                ix = np.linspace(0, cw - 1, W).astype(np.int32)
                img = crop[iy][:, ix]

            apply_vignette_dither(img, strength=0.22)
            return img

        # PART B: Macro Close-Up with natural anticipation tilt, wrist arc flip, and follow-through settle!
        sub_f = f - 60
        img = self.macro_bg.copy()
        add_pixel_glow(img, 420, 44, 155, (255, 206, 112), strength=0.28)
        add_pixel_glow(img, 60, 36, 120, (148, 188, 212), strength=0.14)

        # Natural wrist lift during ticket flip + damped follow-through settle!
        flip_raw = clamp((sub_f - 26) / 22.0, 0.0, 1.0)
        flip_t = ease_in_out(flip_raw)
        # Subtle anticipation dip before flip (sub_f 20..26), lift peak mid-flip, settle bounce after!
        arc_y = math.sin(flip_t * math.pi) * -10.0
        settle_y = math.sin((sub_f - 48) * 0.6) * 3.5 * math.exp(-(sub_f - 48) * 0.18) if sub_f >= 48 else 0.0
        breath_y = math.sin(sub_f * 0.09) * 1.8
        cy = int(round(132 + arc_y + settle_y + breath_y))

        hand_spread = int(round(math.sin(flip_t * math.pi) * 16))
        draw_polygon(img, [(0, cy + 72), (96 - hand_spread, cy + 28), (114 - hand_spread, cy + 62), (0, H)], (44, 88, 78))
        draw_polygon(img, [(0, cy + 72), (96 - hand_spread, cy + 28), (102 - hand_spread, cy + 38), (0, cy + 84)], (82, 134, 118))
        draw_ellipse(img, 116 - hand_spread, cy + 22, 18, 22, (226, 178, 146))
        draw_ellipse(img, 118 - hand_spread, cy + 16, 14, 16, (248, 210, 178))

        draw_polygon(img, [(W, cy + 72), (384 + hand_spread, cy + 28), (366 + hand_spread, cy + 62), (W, H)], (44, 88, 78))
        draw_polygon(img, [(W, cy + 72), (384 + hand_spread, cy + 28), (378 + hand_spread, cy + 38), (W, cy + 84)], (82, 134, 118))
        draw_ellipse(img, 364 + hand_spread, cy + 22, 18, 22, (226, 178, 146))
        draw_ellipse(img, 362 + hand_spread, cy + 16, 14, 16, (248, 210, 178))

        msg_t = ease_out(clamp((sub_f - 45) / 22.0, 0.0, 1.0))
        glow_str = 0.65 + 0.35 * msg_t + 0.12 * math.sin(sub_f * 0.2)

        draw_vintage_ticket_closeup(img, cx=W // 2, cy=cy, flip_progress=flip_t, glow=glow_str, text_reveal=msg_t, scale=1.12)

        if abs(math.cos(flip_t * math.pi)) > 0.6:
            draw_ellipse(img, 133, cy + 14, 12, 7, (204, 156, 126))
            draw_ellipse(img, 134, cy + 12, 10, 6, (250, 214, 184))
            fill_rect(img, 139, cy + 9, 4, 5, (255, 232, 212))
            draw_ellipse(img, 347, cy + 14, 12, 7, (204, 156, 126))
            draw_ellipse(img, 346, cy + 12, 10, 6, (250, 214, 184))
            fill_rect(img, 337, cy + 9, 4, 5, (255, 232, 212))

        for pi in range(16):
            px = int((80 + pi * 26 + math.sin(sub_f * 0.08 + pi) * 18) % W)
            py = int((230 - (sub_f * 0.8 + pi * 17) % 210))
            col = (255, 244, 188) if pi % 2 == 0 else (255, 206, 122)
            fill_rect(img, px, py, 2 if pi % 3 == 0 else 1, 2 if pi % 3 == 0 else 1, col)

        apply_vignette_dither(img, strength=0.25)
        return img


# ==============================================================================
# SHOT 3 — THE JOURNEY (168 frames, 0:13–0:20)
# Grounded rear walk, boot-impact puddle ripples, wind-swaying bushes & scarf!
# ==============================================================================

class Shot3TheJourney:
    def __init__(self):
        self.sky = dither_gradient_v(W, 146, [
            (0.0, (42, 78, 122)), (0.42, (74, 118, 156)),
            (0.78, (128, 156, 170)), (1.0, (176, 174, 162)),
        ])
        draw_pixel_cloud(self.sky, 112, 34, 54, 14, (242, 242, 238), (202, 208, 212), (144, 156, 168), seed=31)
        draw_pixel_cloud(self.sky, 358, 28, 62, 15, (244, 242, 236), (204, 210, 214), (146, 158, 170), seed=32)

        self.far_city = new_layer(W, 146)
        rng = np.random.default_rng(303)
        x = 0
        while x < W:
            bw = int(rng.integers(18, 38))
            bh = int(rng.integers(32, 86))
            by = 146 - bh
            bcol = (84, 72, 64, 255) if (x % 2 == 0) else (98, 76, 62, 255)
            fill_rect(self.far_city, x, by, bw, bh, bcol)
            for wy in range(by + 6, 140, 7):
                for wx in range(x + 3, min(W - 2, x + bw - 3), 5):
                    if rng.random() < 0.25:
                        c = (252, 206, 112, 255) if rng.random() < 0.78 else (244, 168, 88, 255)
                        fill_rect(self.far_city, wx, wy, 2, 2, c)
            x += bw - 2

        self._init_sim()

    def _init_sim(self):
        self.wind = WindField(base_vx=26.0, gust_amp=34.0, freq=0.85, seed=33)
        self.ren = RenBackRig(x=240.0, ground_y=252.0, scale=2.0, lighting='cold')
        self.rain = RainAndRippleSystem(W, H, count=155, seed=303)
        self._last_f = -1

    def _sim_to(self, f):
        if f <= self._last_f:
            self._init_sim()
        for k in range(self._last_f + 1, f + 1):
            t_s = k * DT
            t_n = k / 167.0
            lat_x = 240.0 + math.sin(t_n * math.pi * 1.2) * 8.0
            # Ren glances naturally toward flickering streetlamps as he passes underneath!
            glance = math.sin(t_s * 1.4) * 0.75 if (1.2 < t_s < 5.8) else 0.0
            self.ren.step(DT, forward_speed=40.0, lateral_x=lat_x, wind_field=self.wind, head_turn_target=glance)
            # On exact boot strike, spawn real expanding puddle ripple & splash crown!
            if self.ren.step_event != 0:
                fx, fy = self.ren.foot_pos(self.ren.step_event)
                self.rain.add_ripple(fx, fy, max_r=20.0, life=0.58)
                self.rain.add_splash(fx, fy - 2, life=0.22)
            self.rain.step(DT, wind_field=self.wind, t=t_s, puddle_rects=[(150, 190, 330, H)])
        self._last_f = f

    def render(self, f, n_frames):
        self._sim_to(f)
        t = f / float(max(1, n_frames - 1))
        t_s = f * DT
        img = new_canvas(W, H, (68, 66, 62))
        blit_rgb(img, self.sky, 0, 0)

        city_vis = clamp(1.0 - t * 1.15, 0.08, 1.0)
        blit_rgba(img, self.far_city, int(-t * 14), 0, alpha_scale=city_vis, dither_alpha=True)

        vx, vy = 240 + int(math.sin(t * math.pi) * 12), 138
        fill_rect(img, 0, vy, W, H - vy, (62, 74, 52) if t > 0.45 else (64, 62, 58))
        draw_polygon(img, [(vx - 30, vy), (vx + 30, vy), (W + 60, H), (-60, H)], (74, 72, 68))
        curb_c = (102, 96, 88) if t < 0.5 else (72, 108, 60)
        draw_polygon(img, [(vx - 38, vy), (vx - 28, vy), (-24, H), (-78, H)], curb_c)
        draw_polygon(img, [(vx + 28, vy), (vx + 38, vy), (W + 78, H), (W + 24, H)], curb_c)

        urban_h = lerp(115, 36, ease_in_out(t))
        base_mass = (92, 68, 56) if t < 0.55 else (56, 94, 52)
        draw_polygon(img, [(0, vy - int(urban_h)), (vx - 34, vy - int(urban_h * 0.22)), (vx - 34, vy + 2), (0, H - 18)], base_mass)
        draw_polygon(img, [(W, vy - int(urban_h * 1.06)), (vx + 34, vy - int(urban_h * 0.24)), (vx + 34, vy + 2), (W, H - 18)], base_mass)

        wx_env, _ = self.wind.sample(240, 200, t_s)
        bush_sway = int(round(wx_env * 0.06))

        scroll_b = (f * 0.015) % 1.0
        for k in range(8):
            z0 = (k / 8.0 + scroll_b) % 1.0
            z1 = min(0.99, z0 + 0.115)
            if z0 < 0.05:
                continue
            p0 = z0 ** 1.75
            p1 = z1 ** 1.75
            for side in (-1, 1):
                x_near = int(vx + side * (32 + p1 * 228))
                x_far  = int(vx + side * (32 + p0 * 228))
                yb_near = int(vy + p1 * (H - vy - 12))
                yb_far  = int(vy + p0 * (H - vy - 12))
                h_n = int((urban_h * (0.85 + 0.3 * ((k + (1 if side > 0 else 0)) % 2))) * (0.22 + p1 * 0.92))
                h_f = int((urban_h * (0.85 + 0.3 * ((k + (1 if side > 0 else 0)) % 2))) * (0.22 + p0 * 0.92))
                shade = 0.52 + 0.48 * p1
                raw_w = ((128, 82, 62) if (k % 2 == 0) else (114, 96, 76)) if t < 0.58 else (96, 86, 72)
                wall_c = (int(raw_w[0] * shade), int(raw_w[1] * shade), int(raw_w[2] * shade))
                edge_c = (int(156 * shade), int(134 * shade), int(108 * shade))
                draw_polygon(img, [(x_far, yb_far - h_f), (x_near, yb_near - h_n), (x_near, yb_near), (x_far, yb_far)], wall_c)
                draw_line(img, x_near, yb_near - h_n, x_near, yb_near, edge_c)

                if t < 0.62 and abs(x_near - x_far) > 8:
                    if (k + (0 if side == -1 else 1)) % 2 == 0:
                        xm = (x_near + x_far) // 2
                        ym = (yb_near + yb_far) // 2 - int(h_n * 0.42)
                        win_col = (255, 208, 108) if (k % 3 != 0) else (246, 154, 78)
                        ww = max(3, abs(x_near - x_far) // 3)
                        wh = max(4, h_n // 5)
                        fill_rect(img, xm - ww // 2, ym, ww, wh, win_col)
                        refl_y = min(H - 4, (yb_near + yb_far) // 2 + 4)
                        fill_rect(img, xm - ww // 2, refl_y, ww, max(2, wh // 2), (168, 132, 74))
                if t >= 0.30 and abs(x_near - x_far) > 6:
                    xm = (x_near + x_far) // 2
                    ym = (yb_near + yb_far) // 2
                    # Bushes bend organically with WindField!
                    draw_ellipse(img, xm + bush_sway // 2, ym - 4, max(4, abs(x_near - x_far) // 2), max(4, int(11 * p1 + 3)), (42, 108, 48))
                    draw_ellipse(img, xm - side * 2 + bush_sway, ym - 6, max(3, abs(x_near - x_far) // 3), max(2, int(7 * p1 + 2)), (76, 156, 66))
                    if k % 2 == 0:
                        fcol = (242, 92, 78) if side == -1 else (252, 218, 86)
                        fill_rect(img, xm + bush_sway, ym - 6, 2, 2, fcol)

        for side in (-1, 1):
            draw_line(img, vx + side * 6, vy, vx + side * 64, H, (112, 114, 118), thickness=2)
            draw_line(img, vx + side * 7, vy, vx + side * 65, H, (186, 188, 184), thickness=1)

        scroll = f * 0.19
        for i in range(18):
            z = ((i - scroll) % 18) / 18.0
            if z < 0.04:
                continue
            persp = z * z
            ry = int(vy + persp * (H - vy))
            rw = int(14 + persp * 155)
            th = max(1, int(1 + persp * 4))
            if ry < H:
                fill_rect(img, vx - rw // 2, ry, rw, th, (92, 64, 44))

        for sl_i in range(4):
            z_sl = ((sl_i * 0.25 + 1.0 - (f * 0.017) % 1.0) % 1.0)
            if z_sl < 0.08:
                continue
            p = z_sl ** 1.75
            side = -1 if sl_i % 2 == 0 else 1
            px = int(vx + side * (24 + p * 176))
            py_bot = int(vy + p * (H - vy + 10))
            pole_h = int(36 + p * 155)
            py_top = py_bot - pole_h
            pw = max(1, int(1 + p * 4))
            fill_rect(img, px, py_top, pw, pole_h, (58, 52, 46))
            arm_len = int(8 + p * 34)
            lamp_x = px - side * arm_len
            fill_rect(img, min(px, lamp_x), py_top, arm_len, max(1, pw - 1), (74, 66, 58))
            opp_x = int(vx - side * (24 + p * 176))
            wire_sway = int(math.sin(t_s * 3.2 + sl_i) * 2.5)
            draw_line(img, px, py_top + 6, (px + opp_x) // 2, py_top + 16 + wire_sway, (56, 54, 52))
            draw_line(img, (px + opp_x) // 2, py_top + 16 + wire_sway, opp_x, py_top + 6, (56, 54, 52))

            flicker = 1.0
            if 0.42 < z_sl < 0.72:
                flicker = 0.25 if ((f + sl_i * 3) % 5 in (0, 2)) else 1.08
            abandon_dim = clamp(1.12 - t * 0.35, 0.55, 1.0) * flicker

            draw_circle(img, lamp_x, py_top + 2, max(1, int(2 + p * 2)), (255, 240, 178))
            add_pixel_glow(img, lamp_x, py_top + 2, int(18 + p * 42), (255, 206, 108), strength=0.48 * abandon_dim)
            add_light_cone(img, lamp_x, py_top + 3, int(6 + p * 12), lamp_x, py_bot, int(24 + p * 92), (255, 204, 112), strength=0.25 * abandon_dim)

        puddles = [(222, 224, 34, 6), (256, 206, 26, 5), (236, 242, 42, 7)]
        for pi, (px, py, rx, ry) in enumerate(puddles):
            py_anim = int(vy + ((py - vy + f * 2.2) % (H - vy)))
            scale_p = (py_anim - vy) / float(max(1, H - vy))
            if scale_p > 0.2:
                draw_ellipse(img, px, py_anim, int(rx * scale_p), max(2, int(ry * scale_p)), (96, 136, 158))
                draw_ellipse(img, px, py_anim, int(rx * scale_p * 0.65), max(1, int(ry * scale_p * 0.6)), (142, 178, 196))

        fog_alpha = 0.14 + t * 0.28
        for fi in range(7):
            fx = int((fi * 82 + math.sin(f * 0.03 + fi) * 28) % (W + 80)) - 40
            fy = vy - 10 + (fi % 3) * 11
            draw_dither_puff(img, fx, fy, 68 + (fi % 2) * 20, 18 + int(t * 14), (222, 228, 226), alpha=fog_alpha, seed=310 + fi)

        # Render live expanding puddle ripples BEFORE Ren, then Ren, then ballistic rain & splashes!
        _render_rain_system(img, self.rain)
        self.ren.draw(img)

        for fg_i in range(3):
            prog = ((f * 0.025 + fg_i * 0.33) % 1.0)
            if prog > 0.72:
                side = -1 if fg_i % 2 == 0 else 1
                u = (prog - 0.72) / 0.28
                fx = int(lerp(95, -55, u)) if side == -1 else int(lerp(W - 95, W + 55, u))
                fill_rect(img, fx, 0, 18, H, (38, 28, 22))
                fill_rect(img, fx + (16 if side == -1 else 0), 0, 2, H, (86, 66, 50))
                if fg_i == 1:
                    draw_line(img, fx - 24, 42, fx + 42, 78, (54, 44, 38), thickness=7)
                    draw_line(img, fx - 24, 78, fx + 42, 42, (54, 44, 38), thickness=7)

        apply_vignette_dither(img, strength=0.22)
        return img


# ==============================================================================
# SHOT 4 — THE STATION (168 frames, 0:20–0:27)
# Grounded walk -> natural braking deceleration with scarf inertia -> head tilt -> tunnel headlights!
# ==============================================================================

class Shot4TheStation:
    def __init__(self):
        self.cw, self.ch = 520, 294
        self.bg = dither_gradient_v(self.cw, self.ch, [
            (0.0, (46, 78, 114)), (0.45, (78, 112, 138)),
            (0.85, (112, 126, 130)), (1.0, (74, 68, 62)),
        ])
        draw_brick_wall(self.bg, 0, 48, 300, 172,
                        base_col=(132, 68, 52), dark_col=(98, 48, 38),
                        mortar_col=(68, 56, 48), hi_col=(162, 92, 68), seed=404, bw=12, bh=6)

        draw_ellipse(self.bg, 405, 178, 92, 92, (28, 32, 34))
        fill_rect(self.bg, 313, 178, 184, 52, (28, 32, 34))
        for a_deg in range(180, 361, 8):
            rad = math.radians(a_deg)
            ax = int(405 + math.cos(rad) * 94)
            ay = int(178 + math.sin(rad) * 94)
            fill_rect(self.bg, ax - 4, ay - 4, 9, 9, (148, 132, 110))
            fill_rect(self.bg, ax - 3, ay - 3, 7, 7, (112, 98, 82))

        fill_rect(self.bg, 0, 0, self.cw, 36, (38, 52, 46))
        for rx in range(24, self.cw, 78):
            fill_rect(self.bg, rx, 26, 8, 198, (46, 68, 58))
            fill_rect(self.bg, rx + 2, 26, 2, 198, (86, 118, 98))
            draw_line(self.bg, rx + 8, 54, rx + 36, 30, (58, 82, 68), thickness=2)
            draw_line(self.bg, rx, 54, rx - 28, 30, (58, 82, 68), thickness=2)
        fill_rect(self.bg, 0, 26, self.cw, 5, (42, 62, 54))
        fill_rect(self.bg, 0, 31, self.cw, 2, (92, 124, 102))
        for tx in range(0, self.cw, 16):
            draw_line(self.bg, tx, 8, tx + 16, 26, (62, 86, 74))
            draw_line(self.bg, tx + 16, 8, tx, 26, (62, 86, 74))

        for wx in [48, 134, 220]:
            fill_rect(self.bg, wx, 86, 48, 72, (62, 98, 128))
            draw_ellipse(self.bg, wx + 24, 86, 24, 18, (62, 98, 128))
            draw_rect_outline(self.bg, wx, 86, 48, 72, (148, 130, 108), 2)
            fill_rect(self.bg, wx + 23, 68, 2, 90, (78, 66, 56))
            fill_rect(self.bg, wx, 118, 48, 2, (78, 66, 56))

        for cl_x, cl_y, tilt in [(126, 66, -1), (262, 62, 1)]:
            draw_line(self.bg, cl_x, 30, cl_x + tilt * 3, cl_y - 14, (98, 92, 82))
            draw_circle(self.bg, cl_x + tilt * 3, cl_y, 13, (96, 74, 46), outline=(182, 146, 82))
            draw_circle(self.bg, cl_x + tilt * 3, cl_y, 10, (242, 234, 212))
            draw_line(self.bg, cl_x + tilt * 3 - 5, cl_y - 6, cl_x + tilt * 3 + 7, cl_y + 5, (142, 132, 118))
            draw_line(self.bg, cl_x + tilt * 3, cl_y, cl_x + tilt * 3 - 1, cl_y - 8, (42, 32, 26))
            draw_line(self.bg, cl_x + tilt * 3, cl_y, cl_x + tilt * 3 - 5, cl_y - 4, (42, 32, 26))

        fill_rect(self.bg, 0, 214, self.cw, 80, (92, 86, 78))
        fill_rect(self.bg, 0, 214, self.cw, 4, (152, 144, 130))
        for px in range(0, self.cw, 24):
            draw_line(self.bg, px, 218, px - 14, self.ch, (72, 66, 60))
        draw_polygon(self.bg, [(290, 216), (304, 216), (344, self.ch), (326, self.ch)], (222, 184, 68))
        draw_polygon(self.bg, [(308, 216), (self.cw, 216), (self.cw, self.ch), (350, self.ch)], (44, 40, 38))
        draw_line(self.bg, 346, 216, 405, self.ch, (132, 132, 128), thickness=2)
        draw_line(self.bg, 434, 216, 512, self.ch, (132, 132, 128), thickness=2)

        for fx, fy in [(62, 214), (234, 214)]:
            draw_polygon(self.bg, [(fx - 9, fy - 12), (fx + 9, fy - 12), (fx + 6, fy), (fx - 6, fy)], (178, 88, 56))
            fill_rect(self.bg, fx - 10, fy - 14, 20, 3, (206, 108, 72))
            draw_line(self.bg, fx - 2, fy - 14, fx - 8, fy - 24, (74, 106, 56))
            draw_line(self.bg, fx - 8, fy - 24, fx - 12, fy - 20, (74, 106, 56))
            fill_rect(self.bg, fx - 13, fy - 20, 3, 2, (226, 118, 76))
            draw_line(self.bg, fx + 2, fy - 14, fx + 7, fy - 26, (74, 106, 56))
            draw_line(self.bg, fx + 7, fy - 26, fx + 11, fy - 22, (74, 106, 56))
            fill_rect(self.bg, fx + 10, fy - 22, 3, 2, (242, 188, 74))

        self.bx, self.by, self.bw, self.bh = 152, 86, 118, 36
        fill_rect(self.bg, self.bx - 3, self.by - 3, self.bw + 6, self.bh + 6, (54, 48, 42))
        draw_rect_outline(self.bg, self.bx - 3, self.by - 3, self.bw + 6, self.bh + 6, (164, 132, 78))
        fill_rect(self.bg, self.bx, self.by, self.bw, self.bh, (26, 24, 22))

        self._init_sim()

    def _init_sim(self):
        self.wind = WindField(base_vx=-14.0, gust_amp=18.0, freq=0.7, seed=44)
        self.ren = RenRig(x=34.0, ground_y=232.0, scale=1.05, facing=1, lighting='warm')
        # 9 live wind-swaying Verlet ivy vines!
        self.ivy_chains = []
        for ix, ilen in [(18, 76), (38, 52), (96, 86), (118, 64), (184, 72), (206, 92), (274, 80), (294, 58), (324, 48)]:
            n_nodes = max(6, ilen // 8)
            ch = VerletChain(ix, 30.0, n_nodes=n_nodes, seg_len=ilen / float(n_nodes), gravity=145.0, drag=0.92, wind_scale=0.35)
            ch.reset(ix, 30.0, dir_x=0.0)
            self.ivy_chains.append((ix, 30.0, ch))
        self.rain = RainAndRippleSystem(W, H, count=85, seed=409)
        self._last_f = -1

    def _sim_to(self, f):
        if f <= self._last_f:
            self._init_sim()
        for k in range(self._last_f + 1, f + 1):
            t_s = k * DT
            # Grounded walk from left -> natural braking stop near x=174 with inertia follow-through!
            target_vx = 72.0 if k < 44 else 0.0
            self.ren.step(DT, target_vx=target_vx, wind_field=self.wind, max_accel=160.0, max_decel=190.0)
            # Smooth expressive head tilt up at NOWHERE board (f=50..96), then toward tunnel headlights (f=100+)!
            if k < 48:
                self.ren.head_pitch += (0.0 - self.ren.head_pitch) * 0.15
            elif k < 98:
                self.ren.head_pitch += (0.85 - self.ren.head_pitch) * 0.15
                self.ren.surprised = clamp((k - 56) / 14.0, 0.0, 0.5)
            else:
                self.ren.head_pitch += (0.15 - self.ren.head_pitch) * 0.12
                self.ren.surprised = clamp(0.5 + (k - 102) / 18.0 * 0.45, 0.5, 0.95)
            for ax, ay, ch in self.ivy_chains:
                ch.step(ax, ay, DT, wind_field=self.wind, t=t_s)
            self.rain.step(DT, wind_field=self.wind, t=t_s, puddle_rects=[(0, 215, 310, H)])
        self._last_f = f

    def render(self, f, n_frames):
        self._sim_to(f)
        t = f / float(max(1, n_frames - 1))
        full = self.bg.copy()

        for lx in [72, 198, 294]:
            add_light_cone(full, lx, 34, 14, lx, 226, 98, (255, 224, 152), strength=0.16)
            add_pixel_glow(full, lx, 34, 24, (255, 236, 178), strength=0.32)

        # Render live wind-swaying ivy vines!
        for _ax, _ay, ch in self.ivy_chains:
            _draw_verlet_ivy(full, ch)

        if f >= 52:
            sub = f - 52
            if sub < 14:
                # Mechanical split-flap settling left-to-right into N-O-W-H-E-R-E!
                target = "NOWHERE"
                rng = np.random.default_rng(sub * 19)
                locked = sub // 2
                letters = "".join([target[i] if i < locked else chr(65 + int(rng.integers(0, 26))) for i in range(7)])
                draw_pixel_text(full, letters, self.bx + self.bw // 2, self.by + 8, (218, 154, 62), scale=2, center=True)
                if sub % 3 == 0:
                    fill_rect(full, self.bx + 12 + sub * 6, self.by + 4, 2, 2, (255, 242, 184))
            else:
                pulse = 0.85 + 0.15 * math.sin(sub * 0.25)
                draw_pixel_text(full, "NOWHERE", self.bx + self.bw // 2, self.by + 6, (255, 212, 92), scale=2, spacing=1, center=True, shadow=(104, 52, 22))
                draw_pixel_text(full, "23:59  •  TRACK 0", self.bx + self.bw // 2, self.by + 25, (246, 134, 72), scale=1, center=True)
                add_pixel_glow(full, self.bx + self.bw // 2, self.by + 16, 68, (255, 196, 88), strength=0.34 * pulse)

        # Draw articulated Ren!
        self.ren.draw(full)

        fog_shift = int(math.sin(f * 0.05) * 14)
        add_pixel_glow(full, 404 + fog_shift, 196, 86, (186, 196, 194), strength=0.22)

        if f >= 100:
            ht = ease_in_out(clamp((f - 100) / 62.0, 0.0, 1.0))
            hl_y = int(lerp(182, 188, ht))
            sep = int(lerp(12, 28, ht))
            hl_cx = int(lerp(408, 396, ht))
            hl_r = int(lerp(2, 6, ht))
            for side in (-1, 1):
                hx = hl_cx + side * sep
                add_diagonal_shaft(full, hx, hl_y, 165 + side * 6, 190 + int(ht * 120), 8, 52 + int(ht * 45), (255, 240, 188), strength=0.28 * (0.3 + 0.7 * ht))
                add_pixel_glow(full, hx, hl_y, int(24 + ht * 56), (255, 236, 178), strength=0.68 * (0.35 + 0.65 * ht))
                draw_circle(full, hx, hl_y, hl_r, (255, 252, 236))

        cam_x = int(round(lerp(0, 38, ease_in_out(t))))
        cam_y = int(round(lerp(0, 22, ease_in_out(t))))
        img = full[cam_y:cam_y + H, cam_x:cam_x + W].copy()

        _render_rain_system(img, self.rain, col_far=(134, 146, 152), col_near=(204, 214, 218))
        apply_vignette_dither(img, strength=0.22)
        return img


# ==============================================================================
# SHOT 5 — THE ARRIVAL (168 frames, 0:27–0:34)
# True heavy TrainPhysicsBody (braking friction, leaf-spring pitch dip & stop rebound!),
# wheel-locked rotation, ballistic bouncing sparks, fluid steam jets & wind blast on Ren!
# ==============================================================================

class Shot5TheArrival:
    def __init__(self):
        self.bg = dither_gradient_v(W, H, [
            (0.0, (44, 68, 92)), (0.45, (68, 96, 114)),
            (0.75, (92, 102, 102)), (1.0, (56, 52, 48)),
        ])
        vx, vy = 456, 134
        for gi in range(6):
            p = (gi / 5.0) ** 1.4
            gx = int(lerp(vx, -20, p))
            gy = int(lerp(vy - 36, 0, p))
            fill_rect(self.bg, gx, 0, max(3, int(3 + p * 8)), int(lerp(138, 220, p)), (44, 62, 54))
            draw_line(self.bg, gx, gy, vx, vy - 28, (64, 86, 74), thickness=2)

        draw_polygon(self.bg, [(0, 174), (210, 174), (112, H), (0, H)], (96, 88, 78))
        draw_line(self.bg, 210, 174, 112, H, (162, 150, 134), thickness=3)
        draw_line(self.bg, 194, 174, 92, H, (226, 186, 68), thickness=3)
        draw_polygon(self.bg, [(210, 174), (W, 146), (W, H), (112, H)], (46, 42, 38))
        draw_line(self.bg, 154, H, 452, 152, (138, 138, 134), thickness=3)
        draw_line(self.bg, 268, H, 466, 154, (138, 138, 134), thickness=3)

        self._init_sim()

    def _init_sim(self):
        self.wind = WindField(base_vx=-20.0, gust_amp=18.0, freq=0.75, seed=55)
        # Train travels from x=428 -> target_stop_x=126 with heavy realistic braking & suspension rebound!
        self.train = TrainPhysicsBody(x0=428.0, v0=-122.0, target_stop_x=126.0, wheel_radius=12.0)
        self.sparks = BallisticSparkSystem(seed=505)
        self.steam = SteamPlumeSystem(seed=515)
        self.rain = RainAndRippleSystem(W, H, count=105, seed=511)
        self.ren = RenRig(x=78.0, ground_y=250.0, scale=1.95, facing=1, lighting='cold')
        self._last_f = -1

    def _progress_from_x(self, x):
        return clamp((428.0 - x) / (428.0 - 126.0), 0.0, 1.0)

    def _sim_to(self, f):
        if f <= self._last_f:
            self._init_sim()
        for k in range(self._last_f + 1, f + 1):
            t_s = k * DT
            self.train.step(DT, substeps=4)
            prog = self._progress_from_x(self.train.x)
            sc = lerp(0.28, 1.38, prog)
            y_rail = lerp(154.0, 232.0, prog)
            lx = self.train.x

            # Emit ballistic bouncing sparks proportional to actual braking friction * wheel speed!
            if self.train.brake_force > 0.15 and abs(self.train.v) > 8.0:
                n_sp = int(round(self.train.brake_force * (abs(self.train.v) / 22.0) * 3.5)) + 1
                for w_off in (18, 42, 66):
                    self.sparks.emit(lx + w_off * sc, y_rail - 2.0, max(1, n_sp // 2), dir_vx=1.0, speed_scale=0.5 + 0.5 * sc)
            self.sparks.step(DT, ground_y_fn=lambda px: lerp(180.0, 248.0, clamp((360.0 - px) / 280.0, 0.0, 1.0)))

            # Emit pressurized steam jets from piston cylinders & chimney stack!
            door_open = ease_in_out(clamp((k - 114) / 30.0, 0.0, 1.0))
            if k % 2 == 0 and (not self.train.stopped or k < 138):
                jet_spd = -52.0 if self.train.stopped else -38.0
                self.steam.emit(lx + 24 * sc, y_rail - 8 * sc, jet_spd, -18.0, r0=6 * sc, r_grow=20 * sc, life=1.35, warm_t=door_open * 0.4)
                self.steam.emit(lx + 68 * sc, y_rail - 10 * sc, jet_spd * 0.7, -14.0, r0=7 * sc, r_grow=22 * sc, life=1.45, warm_t=door_open)
            if k % 4 == 0:
                self.steam.emit(lx + 28 * sc, y_rail - 84 * sc, 24.0 + self.train.v * 0.2, -32.0, r0=6 * sc, r_grow=18 * sc, life=1.6, warm_t=0.0)
            self.steam.step(DT, wind_field=self.wind, t=t_s, buoyancy=-26.0)

            # Aerodynamic bow-wave wind from arriving colossal train whips Ren's scarf, coat & hair!
            bow_wave = -abs(self.train.v) * (0.85 * prog) if not self.train.stopped else 0.0
            self.ren.lighting = 'warm' if door_open > 0.35 else 'cold'
            self.ren.head_pitch = lerp(0.55, 0.05, door_open)
            self.ren.surprised = clamp(prog * 0.6 + door_open * 0.35, 0.0, 0.95)
            # Subtle braced stance leaning slightly back against the rush of wind!
            self.ren.body.lean = -0.10 * prog * (1.0 - door_open) + 0.06 * door_open
            self.ren.step(DT, target_vx=0.0, wind_field=self.wind, extra_wind_vx=bow_wave)

            self.rain.step(DT, wind_field=self.wind, t=t_s, puddle_rects=[(0, 190, 180, H)])
        self._last_f = f

    def _draw_perspective_train(self, img, f, door_open):
        prog = self._progress_from_x(self.train.x)
        x_nose = int(round(self.train.x))
        # Apply live leaf-spring bogie heave & pitch dip/rebound to locomotive geometry!
        heave_y = self.train.heave * 0.95
        pitch_dip = self.train.pitch * 45.0
        y_rail = int(round(lerp(154.0, 232.0, prog)))
        sc = lerp(0.28, 1.38, prog)

        iron_d = (26, 38, 32)
        iron_m = (42, 66, 50)
        iron_h = (82, 118, 90)
        iron_spec = (176, 206, 184)
        brass = (222, 172, 78)
        brass_h = (255, 228, 138)
        burg = (128, 42, 40)

        car_start_x = x_nose + int(68 * sc)
        car_end_x = min(W, x_nose + int(360 * sc))
        if car_start_x < W:
            y_bot_0 = int(round(y_rail - 8 * sc + heave_y * 0.6))
            y_top_0 = int(round(y_rail - 78 * sc + heave_y * 0.6))
            y_bot_1 = int(lerp(y_bot_0, 160, 0.72))
            y_top_1 = int(lerp(y_top_0, 112, 0.72))

            draw_polygon(img, [(car_start_x, y_top_0), (car_end_x, y_top_1), (car_end_x, y_bot_1), (car_start_x, y_bot_0)], iron_d)
            yb_s0 = int(lerp(y_top_0, y_bot_0, 0.68))
            yb_s1 = int(lerp(y_top_1, y_bot_1, 0.68))
            yb_e0 = int(lerp(y_top_0, y_bot_0, 0.86))
            yb_e1 = int(lerp(y_top_1, y_bot_1, 0.86))
            draw_polygon(img, [(car_start_x, yb_s0), (car_end_x, yb_s1), (car_end_x, yb_e1), (car_start_x, yb_e0)], burg)
            draw_line(img, car_start_x, yb_s0, car_end_x, yb_s1, brass, thickness=2)
            draw_line(img, car_start_x, y_top_0 + 2, car_end_x, y_top_1 + 2, iron_h, thickness=3)

            for wi in range(6):
                u0 = 0.04 + wi * 0.145
                u1 = u0 + 0.10
                wx0 = int(lerp(car_start_x, car_end_x, u0))
                wx1 = int(lerp(car_start_x, car_end_x, u1))
                if wx0 >= W:
                    break
                wt0 = int(lerp(y_top_0, y_top_1, u0)) + int(lerp(12 * sc, 5, u0))
                wt1 = int(lerp(y_top_0, y_top_1, u1)) + int(lerp(12 * sc, 5, u1))
                wb0 = int(lerp(yb_s0, yb_s1, u0)) - 3
                wb1 = int(lerp(yb_s0, yb_s1, u1)) - 3

                if wi == 0 and door_open > 0.02:
                    db0 = y_bot_0 - 2
                    db1 = int(lerp(y_bot_0, y_bot_1, u1)) - 2
                    draw_polygon(img, [(wx0 - 4, wt0 - 4), (wx1 + 4, wt1 - 4), (wx1 + 4, db1), (wx0 - 4, db0)], (255, 224, 134))
                    draw_polygon(img, [(wx0, wt0), (wx1, wt1), (wx1, db1 - 2), (wx0, db0 - 2)], (255, 248, 210))
                    half_w = max(1, (wx1 - wx0) // 2)
                    slide = int(round(door_open * half_w))
                    if half_w - slide > 1:
                        fill_rect(img, wx0 - 4, wt0 - 4, half_w - slide + 4, db0 - wt0 + 4, iron_m)
                        fill_rect(img, wx1 - (half_w - slide), wt1 - 4, half_w - slide + 4, db1 - wt1 + 4, iron_m)
                    dcx = (wx0 + wx1) // 2
                    dcy = (wt0 + db0) // 2
                    add_diagonal_shaft(img, dcx, dcy, 152, 230, 34, 125, (255, 212, 116), strength=0.48 * door_open)
                    add_pixel_glow(img, dcx, dcy, int(92 * door_open + 16), (255, 218, 122), strength=0.62 * door_open)
                else:
                    draw_polygon(img, [(wx0, wt0), (wx1, wt1), (wx1, wb1), (wx0, wb0)], (255, 218, 118))
                    if wx1 - wx0 > 6:
                        draw_polygon(img, [(wx0 + 2, wt0 + 2), (wx1 - 2, wt1 + 2), (wx1 - 2, wb1 - 2), (wx0 + 2, wb0 - 2)], (255, 246, 202))
                        add_pixel_glow(img, (wx0 + wx1) // 2, (wt0 + wb0) // 2, max(12, int(24 * (1 - u0))), (255, 202, 98), strength=0.22)

        lw = int(74 * sc)
        lh = int(76 * sc)
        lx = x_nose
        # Apply realistic suspension heave & braking pitch dip to locomotive hull!
        ly = int(round(y_rail - lh + heave_y + pitch_dip))

        # Undercarriage & Wheel-Locked Spoked Wheels + Steel Coupling Rod!
        fill_rect(img, lx + int(8 * sc), y_rail - int(14 * sc), lw, int(14 * sc), (22, 24, 22))
        wa = self.train.wheel_angle
        for w_off in [18, 42, 66]:
            wx = lx + int(w_off * sc)
            wy = y_rail - int(9 * sc)
            wr = max(3, int(9 * sc))
            draw_circle(img, wx, wy, wr, iron_d, outline=iron_h)
            draw_circle(img, wx, wy, max(1, wr - 3), burg)
            # Rotating wheel spokes locked strictly to linear distance!
            for sp_i in range(2):
                ang = wa + sp_i * (math.pi * 0.5)
                dx_w = math.cos(ang) * (wr - 2)
                dy_w = math.sin(ang) * (wr - 2)
                draw_line(img, wx - dx_w, wy - dy_w, wx + dx_w, wy + dy_w, brass)
        # Eccentric steel coupling rod connecting driving wheels!
        cr_dx = math.cos(wa) * (4.5 * sc)
        cr_dy = math.sin(wa) * (4.5 * sc)
        draw_line(img, lx + int(18 * sc) + cr_dx, y_rail - int(9 * sc) + cr_dy,
                  lx + int(66 * sc) + cr_dx, y_rail - int(9 * sc) + cr_dy, brass_h, thickness=max(1, int(2.2 * sc)))

        fill_rect(img, lx + int(16 * sc), ly + int(12 * sc), int(56 * sc), int(52 * sc), iron_d)
        fill_rect(img, lx + int(16 * sc), ly + int(16 * sc), int(56 * sc), int(38 * sc), iron_m)
        # Specular reflection slides strictly with train position (physically grounded light reflection!)
        refl_shift = int(abs(self.train.x * 0.65) % max(8, int(42 * sc)))
        fill_rect(img, lx + int(18 * sc), ly + int(18 * sc), int(52 * sc), max(2, int(6 * sc)), iron_h)
        fill_rect(img, lx + int(20 * sc) + refl_shift // 2, ly + int(19 * sc), max(4, int(14 * sc)), max(1, int(3 * sc)), iron_spec)
        for bo in [26, 44, 62]:
            fill_rect(img, lx + int(bo * sc), ly + int(12 * sc), max(1, int(3 * sc)), int(52 * sc), brass)

        fill_rect(img, lx + int(22 * sc), ly - int(6 * sc), int(12 * sc), int(20 * sc), iron_d)
        fill_rect(img, lx + int(19 * sc), ly - int(10 * sc), int(18 * sc), int(5 * sc), brass)

        cx_f = lx + int(16 * sc)
        cy_f = ly + int(38 * sc)
        r_f = max(6, int(24 * sc))
        draw_circle(img, cx_f, cy_f, r_f, iron_d, outline=iron_h)
        draw_circle(img, cx_f, cy_f, int(r_f * 0.78), iron_m, outline=brass)
        draw_circle(img, cx_f, cy_f, int(r_f * 0.22), brass_h)
        draw_polygon(img, [
            (lx - int(12 * sc), y_rail),
            (lx + int(18 * sc), y_rail - int(18 * sc)),
            (lx + int(32 * sc), y_rail),
        ], iron_m)
        for bar in range(4):
            bx_bar = lx - int((8 - bar * 7) * sc)
            draw_line(img, bx_bar, y_rail, lx + int((12 + bar * 4) * sc), y_rail - int(14 * sc), iron_h)

        hl1 = (cx_f - int(6 * sc), cy_f - int(16 * sc))
        hl2 = (cx_f + int(10 * sc), cy_f + int(14 * sc))
        for hx, hy in (hl1, hl2):
            draw_circle(img, hx, hy, max(2, int(5 * sc)), brass)
            draw_circle(img, hx, hy, max(1, int(3.5 * sc)), (255, 252, 232))
            add_diagonal_shaft(img, hx, hy, 162, int(260 * sc), int(10 * sc), int(95 * sc), (255, 240, 188), strength=0.28)
            add_pixel_glow(img, hx, hy, int(46 * sc), (255, 238, 180), strength=0.68)

    def render(self, f, n_frames):
        self._sim_to(f)
        door_open = ease_in_out(clamp((f - 114) / 30.0, 0.0, 1.0))
        img = self.bg.copy()

        self._draw_perspective_train(img, f, door_open)

        # Render fluid-simulated pressurized steam plumes & chimney smoke!
        for x, y, _vx, _vy, r0, r_grow, age, life, warm_t, sid in self.steam.puffs:
            frac = age / max(1e-6, life)
            rx = int(r0 + frac * r_grow)
            ry = int((r0 + frac * r_grow) * 0.68)
            alpha = math.sin(frac * math.pi) * 0.58
            scol = (
                int(lerp(232, 252, warm_t)),
                int(lerp(236, 230, warm_t)),
                int(lerp(234, 186, warm_t)),
            )
            draw_dither_puff(img, x, y, rx, ry, scol, alpha=alpha, seed=sid)

        # Render ballistic bouncing steel sparks with motion-blur velocity tails!
        for px, py, vx, vy, age, life, bright in self.sparks.particles:
            fade = 1.0 - age / max(1e-6, life)
            col = (255, 248, 200) if bright > 0.45 else (255, 162, 54)
            draw_line(img, px, py, px - vx * 0.028, py - vy * 0.028, col)
            if fade > 0.55:
                add_pixel_glow(img, px, py, 8, (255, 174, 62), strength=0.25 * fade)

        # Draw articulated Ren bracing against wind blast, then turning warmly to the golden doorway!
        self.ren.draw(img)

        if door_open > 0.05:
            add_pixel_glow(img, 112, 212, 92, (255, 212, 116), strength=0.38 * door_open)

        _render_rain_system(img, self.rain)

        # Controlled camera rumble physically coupled to train speed, brake force & suspension jolt!
        rumble = (self.train.brake_force * (abs(self.train.v) / 65.0) * 1.8) + abs(self.train.heave_v) * 0.25
        if rumble > 0.15:
            sh_x = int(round(math.sin(f * 3.1) * min(2.4, rumble)))
            sh_y = int(round(math.cos(f * 3.9) * min(2.0, rumble)))
            img = np.roll(np.roll(img, sh_y, axis=0), sh_x, axis=1)

        apply_vignette_dither(img, strength=0.22)
        return img
