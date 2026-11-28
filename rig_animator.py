"""
rig_animator.py — Articulated 2-Bone Skeletal Pixel-Art Character Animator
Eliminates sliding feet, stiff sprite swaps, and rigid blocks.
Combines LocomotionBody + VerletChain cloth/scarf/hair physics with crisp,
pixel-locked, outlined 16-bit articulated limb rasterization.
"""

import math
import numpy as np
from pixel_core import (
    fill_rect, draw_line, draw_circle, draw_ellipse, draw_polygon,
    lerp, clamp
)
from physics_sim import LocomotionBody, VerletChain
from sprites import _palette_boy


def _solve_2bone_ik(x0, y0, tx, ty, L1, L2, bend_dir=1.0):
    """Exact 2-bone analytical IK returning elbow/knee joint (jx, jy) and end (ex, ey)."""
    dx = tx - x0
    dy = ty - y0
    d = math.hypot(dx, dy)
    max_d = max(1e-3, L1 + L2 - 0.15)
    min_d = abs(L1 - L2) + 0.15
    d_clamped = max(min_d, min(max_d, d))
    base_ang = math.atan2(dy, dx)
    cos_a = clamp((L1 * L1 + d_clamped * d_clamped - L2 * L2) / max(1e-6, 2.0 * L1 * d_clamped), -1.0, 1.0)
    ang1 = base_ang + bend_dir * math.acos(cos_a)
    jx = x0 + math.cos(ang1) * L1
    jy = y0 + math.sin(ang1) * L1
    # Actual reachable end
    ex = x0 + (dx / max(1e-6, d)) * d_clamped
    ey = y0 + (dy / max(1e-6, d)) * d_clamped
    return jx, jy, ex, ey


def _draw_capsule(img, x0, y0, x1, y1, r, col, hi_col=None, out_col=None):
    """Crisp pixel-art rounded limb capsule with optional 1px dark outline and rim highlight."""
    steps = max(2, int(math.ceil(math.hypot(x1 - x0, y1 - y0) * 1.4)))
    ir = max(1, int(round(r)))
    if out_col is not None:
        for i in range(steps + 1):
            t = i / float(steps)
            px = int(round(lerp(x0, x1, t)))
            py = int(round(lerp(y0, y1, t)))
            draw_circle(img, px, py, ir + 1, out_col)
    for i in range(steps + 1):
        t = i / float(steps)
        px = int(round(lerp(x0, x1, t)))
        py = int(round(lerp(y0, y1, t)))
        draw_circle(img, px, py, ir, col)
        if hi_col is not None and ir >= 2:
            fill_rect(img, px, py - ir + 1, 1, 1, hi_col)


def _draw_verlet_ribbon(img, chain, thickness, col_main, col_hi, col_dark):
    """Render a VerletChain as a crisp shaded pixel-art scarf or hair ribbon."""
    t = max(1, int(round(thickness)))
    for i in range(chain.n - 1):
        x0, y0 = chain.x[i], chain.y[i]
        x1, y1 = chain.x[i + 1], chain.y[i + 1]
        draw_line(img, x0, y0 + 1, x1, y1 + 1, col_dark, thickness=t)
        draw_line(img, x0, y0, x1, y1, col_main if i % 2 == 1 else col_hi, thickness=t)


# ==============================================================================
# ARTICULATED SIDE-PROFILE RIG FOR REN (THE BOY)
# ==============================================================================

class RenRig:
    """
    Full articulated pixel-art rig for Ren (works cleanly at scale=1.0 or scale=2.0).
    - Zero foot-sliding via LocomotionBody
    - True 2-bone articulated legs (hip->knee->ankle->boot) & arms (shoulder->elbow->hand)
    - Live VerletChain scarf, coat hem & windswept hair tuft responding to inertia & wind!
    """
    def __init__(self, x=100.0, ground_y=230.0, scale=1.0, facing=1, lighting='warm'):
        self.s = float(scale)
        self.lighting = lighting
        self.body = LocomotionBody(x=x, ground_y=ground_y, stride_len=24.0 * self.s, gravity=520.0 * self.s)
        self.body.facing = facing
        self.time = 0.0

        # Secondary overlapping cloth & hair physics!
        self.scarf = VerletChain(x, ground_y - 26 * self.s, n_nodes=6, seg_len=2.1 * self.s,
                                 gravity=95.0 * self.s, drag=0.90, wind_scale=0.65)
        self.coat_tail = VerletChain(x, ground_y - 16 * self.s, n_nodes=4, seg_len=2.5 * self.s,
                                     gravity=160.0 * self.s, drag=0.88, wind_scale=0.45)
        self.hair_tuft = VerletChain(x, ground_y - 34 * self.s, n_nodes=3, seg_len=1.6 * self.s,
                                     gravity=45.0 * self.s, drag=0.86, wind_scale=0.55)
        self._sync_anchors(init=True)

        # Expressive performance state
        self.head_pitch = 0.0   # -1 look down, 0 forward, +1 look up
        self.surprised = 0.0    # 0..1
        self.smile = 0.0        # 0..1
        self.blink_timer = 0.0
        self.arm_ik_target = None  # optional world (tx, ty) for reaching/gripping objects!
        self.back_arm_ik_target = None

    def _neck_pos(self):
        s = self.s
        b = self.body
        # Pelvis vertical arc from gait + landing/anticipation crouch
        spd_norm = clamp(abs(b.vx) / (95.0 * s), 0.0, 1.2)
        gait_bob = -abs(math.sin(b.gait_phase)) * (1.8 if spd_norm < 0.6 else 3.2) * s * min(1.0, spd_norm * 1.8)
        breath = math.sin(self.time * 2.2) * 0.45 * s
        hip_x = b.x
        hip_y = b.y - 14.0 * s + b.crouch * s + gait_bob
        spine_len = 13.0 * s
        nx = hip_x + math.sin(b.lean) * spine_len * b.facing
        ny = hip_y - math.cos(b.lean) * spine_len + breath
        return hip_x, hip_y, nx, ny

    def _sync_anchors(self, init=False):
        hip_x, hip_y, nx, ny = self._neck_pos()
        d = -float(self.body.facing)
        if init:
            self.scarf.reset(nx + d * 2.0 * self.s, ny + 1.0 * self.s, dir_x=d)
            self.coat_tail.reset(hip_x + d * 3.5 * self.s, hip_y - 3.0 * self.s, dir_x=d)
            self.hair_tuft.reset(nx + d * 4.0 * self.s, ny - 6.0 * self.s, dir_x=d)

    def step(self, dt, target_vx=0.0, wind_field=None, max_accel=220.0, max_decel=280.0,
             ground_y=None, extra_wind_vx=0.0):
        self.time += dt
        self.body.step(target_vx, dt, max_accel=max_accel * self.s, max_decel=max_decel * self.s, ground_y=ground_y)
        hip_x, hip_y, nx, ny = self._neck_pos()
        d = -float(self.body.facing)
        # Relative air drag from character motion + ambient wind!
        rel_air = -self.body.vx * 0.72 + extra_wind_vx
        self.scarf.step(nx + d * 2.0 * self.s, ny + 1.0 * self.s, dt, wind_field=wind_field, t=self.time, extra_vx=rel_air)
        self.coat_tail.step(hip_x + d * 3.5 * self.s, hip_y - 2.0 * self.s, dt, wind_field=wind_field, t=self.time, extra_vx=rel_air * 0.65)
        self.hair_tuft.step(nx + d * 4.5 * self.s, ny - 5.5 * self.s, dt, wind_field=wind_field, t=self.time, extra_vx=rel_air * 0.8)

    def is_blinking(self):
        # Organic non-robotic blink pattern (~every 3.4s, brief 0.14s blink)
        cyc = (self.time + 0.7) % 3.6
        return 3.42 <= cyc <= 3.56

    def draw(self, img, cam_ox=0.0, cam_oy=0.0):
        p = _palette_boy(self.lighting)
        s = self.s
        b = self.body
        f = float(b.facing)
        out_c = (24, 18, 16)

        hip_x, hip_y, nx, ny = self._neck_pos()
        hx = hip_x - cam_ox
        hy = hip_y - cam_oy
        nk_x = nx - cam_ox
        nk_y = ny - cam_oy
        gy = b.ground_y - cam_oy

        spd = abs(b.vx)
        spd_norm = clamp(spd / (85.0 * s), 0.0, 1.3)
        is_run = spd > (55.0 * s)

        # --- 1. GROUND CONTACT SHADOW (shrinks softly if airborne!) ---
        air_h = max(0.0, b.ground_y - b.y)
        sh_rx = max(3, int(round((8.5 - air_h * 0.18) * s)))
        sh_ry = max(1, int(round(2.2 * s)))
        # Subtle darkened shadow blend directly on ground plane
        gx0, gx1 = max(0, int(hx - sh_rx)), min(img.shape[1], int(hx + sh_rx + 1))
        gy0, gy1 = max(0, int(gy - sh_ry)), min(img.shape[0], int(gy + sh_ry + 1))
        if gx0 < gx1 and gy0 < gy1:
            yy, xx = np.ogrid[gy0:gy1, gx0:gx1]
            sm = ((xx - hx) / float(sh_rx)) ** 2 + ((yy - gy) / float(sh_ry)) ** 2 <= 1.0
            roi = img[gy0:gy1, gx0:gx1]
            roi[sm] = (roi[sm].astype(np.float32) * 0.58).astype(np.uint8)

        # --- 2. ARTICULATED 2-BONE LEGS (ZERO FOOT-SLIDING!) ---
        L_thigh = 7.1 * s
        L_calf = 7.1 * s

        def compute_foot(phase_offset):
            ph = b.gait_phase + phase_offset
            # Stride amplitude scales smoothly from 0 (idle) -> walk -> run!
            amp = clamp(spd_norm * 1.15, 0.0, 1.0)
            stride_x = (6.8 if is_run else 5.0) * s * amp
            # Planted stance vs airborne swing arc!
            sin_p = math.sin(ph)
            cos_p = math.cos(ph)
            fx = hx + sin_p * stride_x * f
            if not b.grounded:
                # Mid-air stepping down posture!
                fy = hy + 11.5 * s + (1.5 * s if phase_offset > 0 else -1.5 * s)
            elif cos_p > 0.0 and amp > 0.05:
                # Swing leg lifts cleanly in a parabolic arc!
                lift = (cos_p ** 0.85) * (5.2 if is_run else 2.6) * s * amp
                fy = gy - lift
            else:
                # Stance foot is STRICTLY LOCKED to ground_y!
                fy = gy
            return fx, fy

        bf_x, bf_y = compute_foot(math.pi)
        ff_x, ff_y = compute_foot(0.0)

        # Bend knee forward (+f in screen coords where y is down => bend_dir = -f!)
        bk_x, bk_y, bf_x, bf_y = _solve_2bone_ik(hx - 0.8 * s * f, hy, bf_x, bf_y, L_thigh, L_calf, bend_dir=-f)
        fk_x, fk_y, ff_x, ff_y = _solve_2bone_ik(hx + 0.8 * s * f, hy, ff_x, ff_y, L_thigh, L_calf, bend_dir=-f)

        # Back leg + boot
        _draw_capsule(img, hx - 0.8 * s * f, hy, bk_x, bk_y, 1.5 * s, p['pants'], out_col=out_c)
        _draw_capsule(img, bk_x, bk_y, bf_x, bf_y - 1.5 * s, 1.35 * s, p['pants'], out_col=out_c)
        fill_rect(img, bf_x - (1.5 if f > 0 else 3.0) * s, bf_y - 2.5 * s, 4.5 * s, 2.5 * s, p['boot_d'])

        # --- 3. BACK ARM (articulated shoulder -> elbow -> hand) ---
        sh_x = nk_x - 0.5 * s * f
        sh_y = nk_y + 2.5 * s
        arm_amp = clamp(spd_norm * 1.15, 0.0, 1.0)
        if self.back_arm_ik_target is not None:
            btx, bty = self.back_arm_ik_target[0] - cam_ox, self.back_arm_ik_target[1] - cam_oy
        else:
            sw_b = math.sin(b.gait_phase) * (6.2 if is_run else 4.0) * s * arm_amp
            btx = sh_x + sw_b * f + 1.2 * s * f
            bty = sh_y + 9.2 * s - abs(sw_b) * (0.45 if is_run else 0.2)
        be_x, be_y, bh_x, bh_y = _solve_2bone_ik(sh_x, sh_y, btx, bty, 5.2 * s, 5.0 * s, bend_dir=f)
        _draw_capsule(img, sh_x, sh_y, be_x, be_y, 1.45 * s, p['coat_s'], out_col=out_c)
        _draw_capsule(img, be_x, be_y, bh_x, bh_y, 1.3 * s, p['coat_s'], out_col=out_c)
        draw_circle(img, bh_x, bh_y, max(1, int(round(1.3 * s))), p['skin_s'])

        # --- 4. FRONT LEG + BOOT ---
        _draw_capsule(img, hx + 0.8 * s * f, hy, fk_x, fk_y, 1.6 * s, p['pants'], hi_col=p['pants_h'], out_col=out_c)
        _draw_capsule(img, fk_x, fk_y, ff_x, ff_y - 1.5 * s, 1.45 * s, p['pants'], hi_col=p['pants_h'], out_col=out_c)
        fill_rect(img, ff_x - (1.5 if f > 0 else 3.2) * s, ff_y - 2.6 * s, 4.8 * s, 2.6 * s, p['boot_m'])
        fill_rect(img, ff_x - (1.5 if f > 0 else 3.2) * s, ff_y - 1.0 * s, 4.8 * s, 1.0 * s, p['boot_d'])

        # --- 5. BILLOWING OVERSIZED RAINCOAT (follows spine lean + live Verlet coat tail!) ---
        tail_x = self.coat_tail.x[-1] - cam_ox
        tail_y = self.coat_tail.y[-1] - cam_oy
        # Tapered flaring coat polygon connecting shoulders to dynamic billowing coat hem!
        c_top_b = (nk_x - 3.6 * s * f, nk_y + 1.0 * s)
        c_top_f = (nk_x + 3.8 * s * f, nk_y + 1.0 * s)
        c_bot_f = (hx + 5.0 * s * f + math.sin(b.lean) * 1.5 * s * f, hy + 4.8 * s)
        c_bot_b = (tail_x - 2.0 * s * f, max(hy + 2.5 * s, min(hy + 6.5 * s, tail_y + 3.0 * s)))
        draw_polygon(img, [c_top_b, c_top_f, c_bot_f, c_bot_b], p['coat_d'])
        # Midtone body shading
        draw_polygon(img, [
            (lerp(c_top_b[0], c_top_f[0], 0.25), c_top_b[1] + s),
            c_top_f,
            (lerp(c_bot_b[0], c_bot_f[0], 0.85), c_bot_f[1] - s),
            (lerp(c_bot_b[0], c_bot_f[0], 0.30), c_bot_b[1] - s),
        ], p['coat_m'])
        # Crisp rim highlight along front edge + dark outline back edge
        draw_line(img, c_top_f[0], c_top_f[1], c_bot_f[0], c_bot_f[1], p['coat_h'], thickness=max(1, int(round(1.4 * s))))
        draw_line(img, c_top_b[0], c_top_b[1], c_bot_b[0], c_bot_b[1], out_c, thickness=max(1, int(round(1.0 * s))))
        # Brass coat buttons along front lapel
        for bi in (0.22, 0.50, 0.78):
            bx_btn = lerp(c_top_f[0], c_bot_f[0], bi) - 1.5 * s * f
            by_btn = lerp(c_top_f[1], c_bot_f[1], bi)
            fill_rect(img, bx_btn, by_btn, max(1, int(round(1.2 * s))), max(1, int(round(1.2 * s))), p['btn'])

        # --- 6. LIVE VERLET TRAILING SCARF (physically responds to momentum & wind!) ---
        # Draw scarf tail behind collar first
        sc_copy = VerletChain(0, 0, n_nodes=self.scarf.n)
        sc_copy.x = self.scarf.x - cam_ox
        sc_copy.y = self.scarf.y - cam_oy
        _draw_verlet_ribbon(img, sc_copy, 1.8 * s, p['scarf_m'], p['scarf_h'], p['scarf_d'])
        # Collar wrap around neck
        draw_ellipse(img, nk_x, nk_y + 0.8 * s, int(round(4.6 * s)), max(1, int(round(2.0 * s))), p['scarf_d'])
        draw_ellipse(img, nk_x + 0.5 * s * f, nk_y + 0.4 * s, int(round(4.2 * s)), max(1, int(round(1.5 * s))), p['scarf_m'])
        fill_rect(img, nk_x - 1.5 * s, nk_y - 0.5 * s, 4.0 * s, max(1, int(round(1.0 * s))), p['scarf_h'])

        # --- 7. ARTICULATED HEAD, NECK, EXPRESSIVE FACE & LIVE VERLET HAIR ---
        head_cx = nk_x + 0.5 * s * f + self.head_pitch * 0.6 * s * f
        head_cy = nk_y - 5.2 * s - self.head_pitch * 0.8 * s
        # Neck
        fill_rect(img, nk_x - 1.5 * s, nk_y - 2.0 * s, 3.0 * s, 2.5 * s, p['skin_s'])
        # Head silhouette + natural warm skin shading
        draw_circle(img, head_cx, head_cy, int(round(5.0 * s)), out_c)
        draw_circle(img, head_cx, head_cy, int(round(4.4 * s)), p['skin_m'])
        draw_circle(img, head_cx + 1.0 * s * f, head_cy - 0.3 * s, int(round(3.5 * s)), p['skin_l'])
        # Subtle nose profile
        fill_rect(img, head_cx + 4.2 * s * f - (0 if f > 0 else s), head_cy + 0.2 * s - self.head_pitch * 0.7 * s, max(1, int(round(1.2 * s))), max(1, int(round(1.6 * s))), p['skin_l'])

        # Expressive pixel eye (blinks, tilts up/down, reacts!)
        ex = head_cx + 2.4 * s * f - (0 if f > 0 else 1.5 * s)
        ey = head_cy - 0.4 * s - self.head_pitch * 1.1 * s
        if self.is_blinking():
            fill_rect(img, ex, ey + 0.8 * s, max(1, int(round(2.0 * s))), max(1, int(round(0.9 * s))), p['eye'])
        else:
            if self.surprised > 0.3:
                fill_rect(img, ex - 0.5 * s * f, ey, max(1, int(round(1.0 * s))), max(1, int(round(1.8 * s))), (248, 244, 238))
            fill_rect(img, ex, ey, max(1, int(round(1.8 * s))), max(1, int(round(2.0 * s))), p['eye'])
            fill_rect(img, ex + (0.6 if f > 0 else 0.0) * s, ey, max(1, int(round(0.9 * s))), max(1, int(round(0.9 * s))), p['eye_hi'])
        # Warm smile or gentle parted lips in awe
        if self.smile > 0.35:
            fill_rect(img, head_cx + 2.0 * s * f - (0 if f > 0 else 1.5 * s), head_cy + 2.5 * s, max(1, int(round(2.0 * s))), max(1, int(round(0.9 * s))), (174, 88, 76))
        elif self.surprised > 0.4:
            fill_rect(img, head_cx + 2.4 * s * f - (0 if f > 0 else s), head_cy + 2.5 * s, max(1, int(round(1.2 * s))), max(1, int(round(1.0 * s))), p['skin_s'])

        # Sculpted messy dark hair cap + live Verlet back hair lock!
        draw_ellipse(img, head_cx - 0.6 * s * f, head_cy - 3.2 * s, int(round(5.0 * s)), int(round(2.5 * s)), p['hair_d'])
        draw_ellipse(img, head_cx - 2.8 * s * f, head_cy - 0.6 * s, int(round(2.6 * s)), int(round(4.0 * s)), p['hair_d'])
        draw_ellipse(img, head_cx - 1.2 * s * f, head_cy - 2.8 * s, int(round(3.6 * s)), int(round(1.6 * s)), p['hair_m'])
        # Front bangs
        draw_polygon(img, [
            (head_cx + 1.5 * s * f, head_cy - 4.4 * s),
            (head_cx + 5.2 * s * f, head_cy - 1.8 * s),
            (head_cx + 2.0 * s * f, head_cy - 1.8 * s),
        ], p['hair_d'])
        # Lit crown highlight
        draw_line(img, head_cx - 1.5 * s * f, head_cy - 4.8 * s, head_cx + 2.8 * s * f, head_cy - 4.2 * s, p['hair_h'], thickness=max(1, int(round(1.0 * s))))
        # Live Verlet hair tuft fluttering behind head!
        ht_copy = VerletChain(0, 0, n_nodes=self.hair_tuft.n)
        ht_copy.x = self.hair_tuft.x - cam_ox
        ht_copy.y = self.hair_tuft.y - cam_oy
        _draw_verlet_ribbon(img, ht_copy, 1.3 * s, p['hair_m'], p['hair_h'], p['hair_d'])

        # --- 8. FRONT ARM (articulated shoulder -> elbow -> forearm -> hand!) ---
        fsh_x = nk_x - 0.8 * s * f
        fsh_y = nk_y + 2.8 * s
        if self.arm_ik_target is not None:
            ftx, fty = self.arm_ik_target[0] - cam_ox, self.arm_ik_target[1] - cam_oy
            bend = f  # natural elbow bend downward
        else:
            sw_f = -math.sin(b.gait_phase) * (6.8 if is_run else 4.2) * s * arm_amp
            ftx = fsh_x + sw_f * f + (1.6 if is_run else 0.5) * s * f
            fty = fsh_y + (7.6 if is_run else 9.6) * s - max(0.0, sw_f) * (0.55 if is_run else 0.25)
            bend = f
        fe_x, fe_y, fh_x, fh_y = _solve_2bone_ik(fsh_x, fsh_y, ftx, fty, 5.4 * s, 5.2 * s, bend_dir=bend)
        _draw_capsule(img, fsh_x, fsh_y, fe_x, fe_y, 1.55 * s, p['coat_m'], hi_col=p['coat_h'], out_col=out_c)
        _draw_capsule(img, fe_x, fe_y, fh_x, fh_y, 1.4 * s, p['coat_m'], hi_col=p['coat_h'], out_col=out_c)
        draw_circle(img, fh_x, fh_y, max(1, int(round(1.5 * s))), p['skin_l'], outline=p['skin_s'])


# ==============================================================================
# ARTICULATED 3/4 REAR-VIEW RIG FOR REN (SHOT 3)
# ==============================================================================

class RenBackRig:
    """Grounded rear-tracking articulated rig with real boot steps, swinging arms, coat sway, head glance & Verlet scarf."""
    def __init__(self, x=240.0, ground_y=254.0, scale=2.0, lighting='cold'):
        self.s = float(scale)
        self.x = float(x)
        self.ground_y = float(ground_y)
        self.lighting = lighting
        self.time = 0.0
        self.gait_phase = 0.0
        self.step_event = 0  # -1 left foot impact, +1 right foot impact, 0 none
        self._last_step = 0
        self.head_turn = 0.0  # -1 glance left, +1 glance right
        self.scarf = VerletChain(x + 6, ground_y - 54, n_nodes=7, seg_len=4.0, gravity=110.0, drag=0.89, wind_scale=0.85)

    def step(self, dt, forward_speed=42.0, lateral_x=None, wind_field=None, head_turn_target=0.0):
        self.time += dt
        if lateral_x is not None:
            self.x += (lateral_x - self.x) * min(1.0, dt * 4.5)
        self.head_turn += (head_turn_target - self.head_turn) * min(1.0, dt * 4.0)
        # Lock rear walk cycle strictly to forward travel distance!
        self.gait_phase += (forward_speed * dt / 24.0) * math.pi
        cur_step = int(math.floor(self.gait_phase / math.pi))
        self.step_event = 0
        if cur_step != self._last_step:
            self._last_step = cur_step
            self.step_event = -1 if (cur_step % 2 == 0) else 1

        # Update Verlet scarf draped over right shoulder blowing naturally in wind gusts!
        bob = -abs(math.sin(self.gait_phase)) * 3.0
        ax = self.x + 7.0
        ay = self.ground_y - 54.0 + bob
        self.scarf.step(ax, ay, dt, wind_field=wind_field, t=self.time, extra_vx=18.0)

    def foot_pos(self, side):
        """Return (fx, fy) of left (-1) or right (+1) boot for puddle ripple spawning!"""
        return self.x + side * 7.0, self.ground_y

    def draw(self, img):
        p = _palette_boy(self.lighting)
        cx = self.x
        gy = self.ground_y
        out_c = (24, 18, 16)
        ph = self.gait_phase

        # Natural pelvic sway left/right as weight shifts over planted foot!
        weight_sway = math.sin(ph) * 2.4
        bob = -abs(math.sin(ph)) * 3.2
        hx = cx + weight_sway
        hy = gy - 26.0 + bob

        # Ground contact shadow
        draw_ellipse(img, int(cx), int(gy + 1), 17, 4, (44, 42, 38))

        # Alternating grounded legs & boots (with real heel lift on swing foot!)
        l_lift = max(0.0, math.sin(ph)) * 6.5
        r_lift = max(0.0, -math.sin(ph)) * 6.5
        # Left leg
        _draw_capsule(img, hx - 5.5, hy, cx - 6.5, gy - 4 - l_lift, 3.0, p['pants'], out_col=out_c)
        fill_rect(img, cx - 10, gy - 5 - l_lift, 7, 5, p['boot_d'])
        fill_rect(img, cx - 9, gy - 5 - l_lift, 5, 2, p['boot_m'])
        # Right leg
        _draw_capsule(img, hx + 5.5, hy, cx + 6.5, gy - 4 - r_lift, 3.0, p['pants'], out_col=out_c)
        fill_rect(img, cx + 3, gy - 5 - r_lift, 7, 5, p['boot_d'])
        fill_rect(img, cx + 4, gy - 5 - r_lift, 5, 2, p['boot_m'])

        # Swinging articulated arms at sides
        l_sw = -math.sin(ph) * 5.0
        r_sw = math.sin(ph) * 5.0
        _draw_capsule(img, hx - 11, hy - 22, hx - 13.5, hy - 4 + l_sw, 2.8, p['coat_d'], hi_col=p['coat_h'], out_col=out_c)
        draw_circle(img, hx - 13.5, hy - 1 + l_sw, 2, p['skin_s'])
        _draw_capsule(img, hx + 11, hy - 22, hx + 13.5, hy - 4 + r_sw, 2.8, p['coat_d'], hi_col=p['coat_h'], out_col=out_c)
        draw_circle(img, hx + 13.5, hy - 1 + r_sw, 2, p['skin_s'])

        # Oversized billowing raincoat back (ripples gently with wind & stride!)
        hem_sway = math.sin(self.time * 4.2) * 2.5 + 3.0
        draw_polygon(img, [
            (hx - 11, hy - 26), (hx + 11, hy - 26),
            (hx + 15 + hem_sway, hy + 6), (hx - 15 + hem_sway, hy + 6)
        ], p['coat_d'])
        draw_polygon(img, [
            (hx - 8, hy - 25), (hx + 8, hy - 25),
            (hx + 11 + hem_sway, hy + 4), (hx - 11 + hem_sway, hy + 4)
        ], p['coat_m'])
        # Natural vertical coat fold shadow + wet shoulder rim highlights
        draw_line(img, hx, hy - 22, hx + hem_sway * 0.7, hy + 4, p['coat_s'], thickness=2)
        draw_line(img, hx - 11, hy - 26, hx - 15 + hem_sway, hy + 6, p['coat_h'], thickness=2)
        draw_line(img, hx + 11, hy - 26, hx + 15 + hem_sway, hy + 6, p['coat_h'], thickness=2)
        # Folded raincoat hood
        fill_rect(img, hx - 8, hy - 26, 16, 7, p['coat_m'])
        fill_rect(img, hx - 8, hy - 26, 16, 2, p['coat_h'])
        fill_rect(img, hx - 7, hy - 20, 14, 2, p['coat_s'])

        # Live Verlet scarf around neck & streaming naturally in the wind!
        fill_rect(img, hx - 8, hy - 30, 16, 4, p['scarf_m'])
        fill_rect(img, hx - 7, hy - 30, 14, 2, p['scarf_h'])
        _draw_verlet_ribbon(img, self.scarf, 3.2, p['scarf_m'], p['scarf_h'], p['scarf_d'])

        # Back of head + subtle left/right glance profile!
        head_x = hx + self.head_turn * 2.0
        head_y = hy - 39
        draw_circle(img, head_x, head_y, 9, out_c)
        draw_circle(img, head_x, head_y, 8, p['hair_d'])
        draw_circle(img, head_x, head_y - 1, 6, p['hair_m'])
        # Top streetlight rim light on hair
        draw_line(img, head_x - 5, head_y - 7, head_x + 5, head_y - 7, p['hair_h'], thickness=2)
        # Cheek/ear peeking subtly when Ren glances toward a flickering streetlamp!
        if abs(self.head_turn) > 0.25:
            side = 1 if self.head_turn > 0 else -1
            fill_rect(img, head_x + side * 6 - 1, head_y, 3, 4, p['skin_m'])


# ==============================================================================
# ARTICULATED GRANDFATHER RIG (CONTINUOUS STAND -> WAVE -> KNEEL -> EMBRACE!)
# ==============================================================================

class GrandfatherRig:
    """
    Smoothly articulated elderly grandfather rig with continuous pose blending:
      - Standing breath & weight shift
      - Graceful arched greeting wave (shoulder -> elbow -> hand follow-through)
      - Smooth continuous drop to one knee (no abrupt sprite swap!)
      - Momentum-absorbing spring rock-back when Ren runs into his arms!
    """
    def __init__(self, x=320.0, ground_y=232.0, scale=1.0):
        self.s = float(scale)
        self.x = float(x)
        self.ground_y = float(ground_y)
        self.time = 0.0
        self.kneel_t = 0.0      # 0=standing -> 1=kneeling on one knee
        self.wave_t = 0.0       # 0=relaxed -> 1=hand raised warmly
        self.open_arms_t = 0.0  # 0=relaxed -> 1=arms swept open to catch Ren
        self.hug_t = 0.0        # 0=open -> 1=wrapped tightly around Ren
        self.rock_x = 0.0       # momentum-absorption rock-back spring
        self.rock_v = 0.0

    def apply_hug_impact(self, impulse=24.0):
        """Absorb Ren's sprinting impact momentum smoothly into Grandfather's kneeling balance!"""
        self.rock_v += impulse * self.s

    def step(self, dt, target_kneel=0.0, target_wave=0.0, target_open=0.0, target_hug=0.0):
        self.time += dt
        self.kneel_t += (target_kneel - self.kneel_t) * min(1.0, dt * 4.5)
        self.wave_t += (target_wave - self.wave_t) * min(1.0, dt * 4.2)
        self.open_arms_t += (target_open - self.open_arms_t) * min(1.0, dt * 5.2)
        self.hug_t += (target_hug - self.hug_t) * min(1.0, dt * 6.5)

        # Damped spring-damper momentum absorption rock-back!
        k_r, c_r = 48.0, 8.2
        self.rock_v += (-k_r * self.rock_x - c_r * self.rock_v) * dt
        self.rock_x += self.rock_v * dt

    def draw(self, img, cam_ox=0.0, cam_oy=0.0, orbit_shift=0.0):
        s = self.s
        gx = self.x + self.rock_x + orbit_shift - cam_ox
        gy = self.ground_y - cam_oy
        out_c = (32, 22, 18)

        # Natural warm golden-hour grandfather palette
        hair_h = (255, 250, 238)
        hair_m = (224, 218, 210)
        hair_s = (168, 162, 156)
        skin_l = (252, 214, 178)
        skin_m = (226, 176, 138)
        skin_s = (178, 126, 96)
        card_h = (192, 138, 92)
        card_m = (142, 94, 62)
        card_d = (94, 58, 38)
        card_rim = (254, 210, 128)
        shirt = (248, 238, 214)
        pants_m = (74, 68, 64)
        pants_d = (48, 44, 42)
        shoe = (78, 48, 32)

        k = self.kneel_t
        br = math.sin(self.time * 1.6) * 0.45 * s

        # Ground contact shadow expands slightly when kneeling
        sh_rx = int(round(lerp(9.0, 13.5, k) * s))
        draw_ellipse(img, int(gx + k * 2 * s), int(gy + 1), sh_rx, max(1, int(round(2.6 * s))), (116, 86, 58))

        # --- PELVIS & CONTINUOUS STAND-TO-KNEEL ARTICULATED LEGS ---
        hip_x = gx + k * 2.5 * s
        hip_y = gy - lerp(17.6, 9.5, k) * s
        L_th = 8.4 * s
        L_ca = 8.4 * s

        # Back leg (straight when standing k=0; extends back onto kneeling knee smoothly as k -> 1!)
        bfoot_x = gx + lerp(1.6, 8.5, k) * s
        bfoot_y = gy - 1.2 * s
        bk_x, bk_y, bfoot_x, bfoot_y = _solve_2bone_ik(hip_x + 1.0 * s, hip_y, bfoot_x, bfoot_y, L_th, L_ca, bend_dir=1.0)
        _draw_capsule(img, hip_x + 1.0 * s, hip_y, bk_x, bk_y, 1.8 * s, pants_d, out_col=out_c)
        _draw_capsule(img, bk_x, bk_y, bfoot_x, bfoot_y, 1.6 * s, pants_d, out_col=out_c)
        fill_rect(img, bfoot_x - 2.0 * s, gy - 2.8 * s, 4.8 * s, 2.8 * s, shoe)

        # Front leg (straight when standing k=0; bends cleanly to 90 deg when kneeling!)
        ffoot_x = gx - lerp(1.8, 5.2, k) * s
        ffoot_y = gy - 1.2 * s
        fk_x, fk_y, ffoot_x, ffoot_y = _solve_2bone_ik(hip_x - 1.2 * s, hip_y, ffoot_x, ffoot_y, L_th, L_ca, bend_dir=1.0)
        _draw_capsule(img, hip_x - 1.2 * s, hip_y, fk_x, fk_y, 1.9 * s, pants_m, out_col=out_c)
        _draw_capsule(img, fk_x, fk_y, ffoot_x, ffoot_y, 1.7 * s, pants_m, out_col=out_c)
        fill_rect(img, ffoot_x - 3.2 * s, gy - 2.8 * s, 5.2 * s, 2.8 * s, shoe)

        # --- TORSO (gentle loving lean forward toward Ren when kneeling/hugging) ---
        lean = lerp(0.05, 0.22, k) - self.rock_x * 0.03
        nk_x = hip_x - math.sin(lean) * 16.5 * s
        nk_y = hip_y - math.cos(lean) * 16.5 * s + br

        # Back arm (reaches forward-left to catch/embrace Ren!)
        sh_x = nk_x
        sh_y = nk_y + 3.0 * s
        if self.open_arms_t > 0.05 or self.hug_t > 0.05:
            reach_x = sh_x - lerp(2.0, 12.5, max(self.open_arms_t, self.hug_t)) * s
            reach_y = sh_y + lerp(11.0, 4.5, max(self.open_arms_t, self.hug_t)) * s
            be_x, be_y, bh_x, bh_y = _solve_2bone_ik(sh_x, sh_y, reach_x, reach_y, 6.8 * s, 6.5 * s, bend_dir=-1.0)
            _draw_capsule(img, sh_x, sh_y, be_x, be_y, 1.7 * s, card_d, out_col=out_c)
            _draw_capsule(img, be_x, be_y, bh_x, bh_y, 1.5 * s, card_d, out_col=out_c)
            draw_circle(img, bh_x, bh_y, max(1, int(round(1.6 * s))), skin_m)

        # Warm wool cardigan torso + cream collared shirt!
        draw_polygon(img, [
            (nk_x - 4.5 * s, nk_y + 1.0 * s), (nk_x + 4.8 * s, nk_y + 1.0 * s),
            (hip_x + 5.0 * s, hip_y + 1.5 * s), (hip_x - 4.5 * s, hip_y + 1.5 * s)
        ], card_d)
        draw_polygon(img, [
            (nk_x - 3.6 * s, nk_y + 1.5 * s), (nk_x + 3.8 * s, nk_y + 1.5 * s),
            (hip_x + 4.0 * s, hip_y + 0.5 * s), (hip_x - 3.6 * s, hip_y + 0.5 * s)
        ], card_m)
        # Golden sunset rim along back of cardigan
        draw_line(img, nk_x + 4.5 * s, nk_y + 1.5 * s, hip_x + 4.8 * s, hip_y + 1.0 * s, card_rim, thickness=max(1, int(round(1.5 * s))))
        # Cream shirt chest V
        draw_polygon(img, [
            (nk_x - 3.8 * s, nk_y + 1.5 * s), (nk_x - 0.5 * s, nk_y + 1.5 * s),
            (nk_x - 2.6 * s, nk_y + 9.0 * s)
        ], shirt)

        # --- ARTICULATED HEAD (gently tilts down toward Ren when kneeling/hugging!) ---
        head_x = nk_x - 1.2 * s
        head_y = nk_y - 5.2 * s + k * 0.8 * s
        draw_circle(img, head_x, head_y, int(round(5.0 * s)), out_c)
        draw_circle(img, head_x, head_y, int(round(4.4 * s)), skin_m)
        draw_circle(img, head_x - 1.0 * s, head_y - 0.2 * s, int(round(3.4 * s)), skin_l)
        # Gentle nose facing left
        fill_rect(img, head_x - 5.0 * s, head_y, max(1, int(round(1.4 * s))), max(1, int(round(1.8 * s))), skin_l)
        # Warm glasses & eyes (softly closed during the embrace!)
        ex = head_x - 3.4 * s
        ey = head_y - 0.4 * s
        if self.hug_t > 0.5:
            fill_rect(img, ex, ey + 0.8 * s, max(1, int(round(2.0 * s))), max(1, int(round(0.9 * s))), (44, 30, 26))
        else:
            fill_rect(img, ex, ey, max(1, int(round(1.8 * s))), max(1, int(round(1.8 * s))), (38, 26, 22))
            fill_rect(img, ex, ey - 0.8 * s, max(1, int(round(2.2 * s))), max(1, int(round(0.8 * s))), (255, 248, 212))  # glasses glint
        # Soft silver mustache & gentle smile
        fill_rect(img, head_x - 4.2 * s, head_y + 2.2 * s, 3.4 * s, max(1, int(round(1.3 * s))), hair_m)
        # Silver-white neatly parted hair
        draw_ellipse(img, head_x + 0.6 * s, head_y - 3.4 * s, int(round(4.8 * s)), int(round(2.2 * s)), hair_h)
        draw_ellipse(img, head_x + 3.0 * s, head_y - 0.5 * s, int(round(2.4 * s)), int(round(3.8 * s)), hair_m)
        draw_line(img, head_x + 4.4 * s, head_y - 3.0 * s, head_x + 4.4 * s, head_y + 2.2 * s, hair_h, thickness=max(1, int(round(1.0 * s))))

        # --- FRONT ARM (continuous blend: relaxed -> graceful raised wave -> welcoming open -> warm hug!) ---
        if self.hug_t > 0.05:
            # Wraps gently around Ren's shoulders/back!
            ht = self.hug_t
            tx = sh_x - lerp(13.0, 15.5, ht) * s
            ty = sh_y + lerp(3.0, 5.2, ht) * s
            bend = -1.0
        elif self.open_arms_t > 0.05:
            ot = self.open_arms_t
            tx = sh_x - lerp(2.0, 13.5, ot) * s
            ty = sh_y + lerp(11.5, 2.5, ot) * s
            bend = -1.0
        elif self.wave_t > 0.05:
            # Smooth graceful waving arc (shoulder lifts, elbow follows, hand waves gently!)
            wt = self.wave_t
            wave_sway = math.sin(self.time * 4.5) * 2.2 * s * wt
            tx = sh_x - lerp(1.5, 8.8, wt) * s + wave_sway
            ty = sh_y + lerp(11.8, -8.5, wt) * s
            bend = -1.0
        else:
            tx = sh_x - 1.5 * s
            ty = sh_y + 11.8 * s
            bend = -1.0

        fe_x, fe_y, fh_x, fh_y = _solve_2bone_ik(sh_x + 1.0 * s, sh_y, tx, ty, 7.0 * s, 6.8 * s, bend_dir=bend)
        _draw_capsule(img, sh_x + 1.0 * s, sh_y, fe_x, fe_y, 1.8 * s, card_m, hi_col=card_h, out_col=out_c)
        _draw_capsule(img, fe_x, fe_y, fh_x, fh_y, 1.65 * s, card_m, hi_col=card_h, out_col=out_c)
        draw_circle(img, fh_x, fh_y, max(1, int(round(1.8 * s))), skin_l, outline=skin_s)


# ==============================================================================
# ARTICULATED SHOT 6 MEMORY PASSENGERS (SMOOTH HEAD TURNS, BLINKS, PENDULUM BALLOON)
# ==============================================================================

def draw_girl_balloon_animated(img, x, y_seat, turn_t, time_s, balloon_pendulum):
    """
    2x-scale expressive seated little girl holding a glossy red balloon driven by live BalloonPendulum physics.
    Features continuous smooth head turn (0 -> 1), natural blinking, shoulder shift, and blossoming smile!
    """
    cx = int(round(x))
    by = int(round(y_seat))
    br = math.sin(time_s * 1.9) * 0.9
    out_c = (32, 22, 20)

    # Hand holding balloon string
    hand_x = cx + 10
    hand_y = by - 36 + br
    bx, by_bal = balloon_pendulum.tip(hand_x, hand_y)

    # Curved tensioned balloon string (quadratic Bezier from hand to buoyant balloon!)
    mid_x = (hand_x + bx) * 0.5 + math.sin(balloon_pendulum.theta) * 4.0
    mid_y = (hand_y + by_bal) * 0.5
    prev_px, prev_py = hand_x, hand_y
    for si in range(1, 9):
        u = si / 8.0
        px = (1 - u) ** 2 * hand_x + 2 * (1 - u) * u * mid_x + u ** 2 * bx
        py = (1 - u) ** 2 * hand_y + 2 * (1 - u) * u * mid_y + u ** 2 * (by_bal + 12)
        draw_line(img, prev_px, prev_py, px, py, (242, 232, 212))
        prev_px, prev_py = px, py

    # Glossy vibrant red helium balloon
    draw_ellipse(img, int(bx), int(by_bal), 12, 14, (176, 30, 38))
    draw_ellipse(img, int(bx - 2), int(by_bal - 2), 10, 12, (232, 48, 56))
    fill_rect(img, int(bx - 6), int(by_bal - 8), 4, 5, (255, 168, 174))
    fill_rect(img, int(bx - 6), int(by_bal - 8), 2, 2, (255, 236, 240))
    fill_rect(img, int(bx - 1), int(by_bal + 14), 3, 2, (164, 28, 36))

    # Seated dangling legs & shoes swinging gently!
    leg_sw = math.sin(time_s * 1.5) * 1.6
    fill_rect(img, cx - 7, by - 16, 4, 12, (246, 210, 180))
    fill_rect(img, cx + 3, by - 16, 4, 12, (246, 210, 180))
    fill_rect(img, cx - 8, by - 5 + leg_sw, 6, 4, (118, 42, 42))
    fill_rect(img, cx + 2, by - 5 - leg_sw, 6, 4, (118, 42, 42))

    # Sunny yellow sundress + subtle shoulder shift as she turns toward Ren!
    sh_shift = int(round(turn_t * 2.0))
    draw_polygon(img, [
        (cx - 10, by - 44 + br), (cx + 10, by - 44 + br),
        (cx + 13, by - 14), (cx - 13, by - 14)
    ], (208, 152, 54))
    draw_polygon(img, [
        (cx - 8, by - 44 + br), (cx + 8, by - 44 + br),
        (cx + 10, by - 15), (cx - 10, by - 15)
    ], (244, 198, 86))
    fill_rect(img, cx - 8, by - 44 + br, 4, 26, (255, 234, 146))
    fill_rect(img, cx - 6, by - 46 + br, 12, 4, (254, 248, 234))

    # Right articulated arm gripping the balloon string
    _draw_capsule(img, cx + 8, by - 40 + br, hand_x, hand_y, 2.5, (248, 214, 184), out_col=out_c)
    draw_circle(img, hand_x, hand_y, 3, (254, 222, 192))

    # Smooth continuous turning head!
    hx = cx - sh_shift
    hy = by - 58 + br
    # Dark bob hair silhouette
    draw_circle(img, hx, hy, 12, out_c)
    draw_circle(img, hx, hy, 11, (42, 30, 28))
    # Warm sunlit face oval shifting smoothly from 3/4-left (turn_t=0) -> full front facing Ren (turn_t=1)!
    face_ox = int(round(lerp(-3.5, 0.0, turn_t)))
    draw_ellipse(img, hx + face_ox, hy + 2, 8, 9, (250, 214, 184))
    draw_ellipse(img, hx + face_ox - 2, hy + 1, 5, 6, (255, 228, 198))
    # Bangs & vibrant red hair ribbon
    fill_rect(img, hx - 10, hy - 10, 20, 6, (58, 42, 38))
    fill_rect(img, hx - 6 + face_ox // 2, hy - 12, 6, 4, (232, 48, 56))
    # Natural blinking (~every 3.2s)
    blink = 3.05 <= ((time_s + 1.2) % 3.2) <= 3.18
    ey = int(hy + 1)
    ex_l = int(hx + lerp(-6.0, -4.5, turn_t))
    ex_r = int(hx + lerp(-1.0, 3.0, turn_t))
    if blink:
        fill_rect(img, ex_l, ey + 2, 3, 1, (34, 22, 20))
        fill_rect(img, ex_r, ey + 2, 3, 1, (34, 22, 20))
    else:
        fill_rect(img, ex_l, ey, 3, 3, (34, 22, 20))
        fill_rect(img, ex_l + 1, ey, 1, 1, (255, 250, 238))
        if turn_t > 0.25:
            fill_rect(img, ex_r, ey, 3, 3, (34, 22, 20))
            fill_rect(img, ex_r + 1, ey, 1, 1, (255, 250, 238))
    # Warm rosy cheeks & blossoming gentle smile as turn_t -> 1!
    if turn_t > 0.55:
        smile_w = int(round(lerp(3, 7, (turn_t - 0.55) / 0.45)))
        fill_rect(img, hx - 7, hy + 5, 2, 2, (242, 156, 148))
        fill_rect(img, hx + 5, hy + 5, 2, 2, (242, 156, 148))
        fill_rect(img, hx - smile_w // 2, hy + 7, smile_w, 2, (182, 86, 78))
        if turn_t > 0.8:
            fill_rect(img, hx - 2, hy + 8, 4, 1, (254, 238, 228))
    else:
        fill_rect(img, hx + face_ox - 1, hy + 7, 3, 1, (192, 128, 110))


def draw_old_man_animated(img, x, y_seat, time_s):
    """2x-scale seated elderly passenger who subtly lowers & rustles his newspaper and breathes naturally."""
    cx = int(round(x))
    by = int(round(y_seat))
    br = math.sin(time_s * 1.4) * 0.8
    # Occasional gentle paper rustle & glance over glasses
    rustle = math.sin(time_s * 2.2) * 1.4 + (3.5 if 2.8 < (time_s % 6.0) < 4.2 else 0.0)
    fill_rect(img, cx - 10, by - 22, 20, 16, (64, 58, 54))
    fill_rect(img, cx - 10, by - 6, 8, 6, (56, 38, 28))
    fill_rect(img, cx + 2, by - 6, 8, 6, (56, 38, 28))
    # Warm brown tweed coat
    fill_rect(img, cx - 14, by - 54 + br, 28, 34, (112, 86, 62))
    fill_rect(img, cx - 12, by - 54 + br, 22, 30, (144, 112, 82))
    # Head + tweed flat cap
    hy = by - 74 + br
    draw_ellipse(img, cx, int(hy + 8), 8, 10, (242, 198, 166))
    fill_rect(img, cx - 10, hy - 4, 20, 8, (94, 74, 56))
    fill_rect(img, cx - 12, hy + 2, 24, 3, (68, 52, 40))
    fill_rect(img, cx - 5, hy + 8, 4, 2, (255, 244, 202))
    fill_rect(img, cx + 2, hy + 8, 4, 2, (255, 244, 202))
    # Broadsheet newspaper with animated rustle!
    ny = int(by - 52 + rustle)
    fill_rect(img, cx - 20, ny, 40, 26, (238, 226, 196))
    fill_rect(img, cx - 18, ny + 2, 16, 22, (250, 242, 218))
    fill_rect(img, cx + 2, ny + 2, 16, 22, (226, 212, 182))
    fill_rect(img, cx, ny, 2, 26, (164, 146, 118))
    for r in range(ny + 4, ny + 22, 4):
        fill_rect(img, cx - 16, r, 12, 2, (138, 126, 112))
        fill_rect(img, cx + 4, r, 12, 2, (130, 118, 104))
    draw_circle(img, cx - 20, ny + 12, 3, (246, 204, 172))
    draw_circle(img, cx + 20, ny + 12, 3, (232, 190, 158))


def draw_woman_window_animated(img, x, y_seat, time_s):
    """2x-scale seated woman in natural forest-green wool coat gazing pensively out the rainy window."""
    cx = int(round(x))
    by = int(round(y_seat))
    br = math.sin(time_s * 1.2 + 1.0) * 0.8
    # Natural forest-green coat & skirt
    fill_rect(img, cx - 12, by - 50 + br, 24, 44, (38, 76, 54))
    fill_rect(img, cx - 10, by - 50 + br, 18, 40, (56, 104, 72))
    fill_rect(img, cx + 6, by - 50 + br, 4, 36, (92, 146, 102))
    # Cream scarf
    fill_rect(img, cx - 8, by - 52 + br, 16, 6, (244, 228, 198))
    # Hand gently resting near chin
    draw_circle(img, cx + 6, by - 56 + br, 3, (250, 214, 186))
    # Head facing right toward window with subtle blink
    hy = by - 72 + br
    draw_ellipse(img, cx + 1, int(hy + 10), 8, 9, (248, 212, 184))
    fill_rect(img, cx + 8, hy + 10, 2, 4, (248, 212, 184))
    blink = 3.6 <= (time_s % 3.8) <= 3.72
    if blink:
        fill_rect(img, cx + 4, hy + 10, 3, 1, (36, 24, 22))
    else:
        fill_rect(img, cx + 4, hy + 9, 2, 3, (36, 24, 22))
    # Auburn hair & bun
    draw_ellipse(img, cx - 1, int(hy + 4), 9, 5, (112, 54, 38))
    fill_rect(img, cx - 10, hy + 4, 8, 12, (88, 40, 30))
    draw_circle(img, cx - 11, int(hy + 9), 5, (128, 64, 44))
    fill_rect(img, cx + 2, hy, 6, 2, (172, 98, 68))
