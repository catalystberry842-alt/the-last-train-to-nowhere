"""
sprites.py — Hand-Crafted Pixel-Art Character Sprite Sheets & Hero Props
Maintains strict visual consistency for Ren (the boy), his Grandfather,
childhood memory passengers, vintage railway ticket, and the Midnight Train.
"""

import math
import numpy as np
from pixel_core import (
    new_layer, fill_rect, draw_line, draw_circle, draw_ellipse,
    draw_polygon, draw_rect_outline, draw_pixel_text, lerp, clamp,
    add_pixel_glow, hex_tup
)


def _palette_boy(lighting='cold'):
    """Consistent natural lifelike color palette for the boy (Ren), adapted gently to scene lighting."""
    if lighting == 'cold':
        return {
            'hair_d': (32, 26, 24),
            'hair_m': (56, 46, 42),
            'hair_h': (108, 96, 86),
            'skin_l': (248, 212, 184),
            'skin_m': (222, 178, 148),
            'skin_s': (172, 128, 104),
            'eye':    (26, 20, 18),
            'eye_hi': (255, 250, 240),
            'coat_h': (108, 164, 148),
            'coat_m': (54, 108, 96),
            'coat_d': (34, 72, 66),
            'coat_s': (22, 46, 44),
            'scarf_h': (242, 122, 86),
            'scarf_m': (204, 72, 52),
            'scarf_d': (136, 42, 32),
            'pants':  (48, 44, 42),
            'pants_h': (74, 68, 64),
            'boot_m': (116, 70, 44),
            'boot_d': (68, 40, 26),
            'btn':    (216, 178, 96),
        }
    elif lighting == 'warm':
        return {
            'hair_d': (34, 24, 20),
            'hair_m': (62, 46, 38),
            'hair_h': (136, 102, 74),
            'skin_l': (254, 220, 188),
            'skin_m': (232, 184, 148),
            'skin_s': (180, 128, 98),
            'eye':    (28, 20, 18),
            'eye_hi': (255, 250, 232),
            'coat_h': (124, 172, 146),
            'coat_m': (62, 114, 96),
            'coat_d': (38, 76, 66),
            'coat_s': (24, 48, 44),
            'scarf_h': (250, 138, 88),
            'scarf_m': (214, 78, 52),
            'scarf_d': (142, 46, 32),
            'pants':  (52, 44, 40),
            'pants_h': (80, 68, 60),
            'boot_m': (126, 76, 46),
            'boot_d': (74, 42, 26),
            'btn':    (238, 198, 108),
        }
    else:  # 'sunset' golden sunlight rim light
        return {
            'hair_d': (38, 26, 20),
            'hair_m': (72, 50, 38),
            'hair_h': (246, 188, 104),
            'skin_l': (255, 224, 188),
            'skin_m': (236, 186, 146),
            'skin_s': (186, 130, 96),
            'eye':    (30, 20, 18),
            'eye_hi': (255, 252, 232),
            'coat_h': (246, 196, 116),
            'coat_m': (66, 122, 102),
            'coat_d': (42, 82, 68),
            'coat_s': (28, 54, 46),
            'scarf_h': (255, 168, 98),
            'scarf_m': (224, 84, 54),
            'scarf_d': (148, 48, 34),
            'pants':  (56, 48, 42),
            'pants_h': (92, 76, 62),
            'boot_m': (136, 80, 46),
            'boot_d': (80, 44, 26),
            'btn':    (254, 218, 124),
        }


def _px(layer, x, y, col, w=1, h=1):
    """Set opaque pixel(s) on an RGBA sprite layer."""
    ix, iy = int(round(x)), int(round(y))
    lh, lw = layer.shape[:2]
    x0, y0 = max(0, ix), max(0, iy)
    x1, y1 = min(lw, ix + w), min(lh, iy + h)
    if x0 < x1 and y0 < y1:
        layer[y0:y1, x0:x1, :3] = col
        layer[y0:y1, x0:x1, 3] = 255


def boy_side_sprite(pose='idle', phase=0.0, lighting='cold', look_up=False, surprised=False, blink=False, wind=0.5):
    """
    Hand-crafted 28x44 RGBA pixel sprite of the boy (Ren) facing RIGHT.
    Poses: 'idle', 'walk', 'run', 'step_down', 'look_window'
    """
    p = _palette_boy(lighting)
    spr = new_layer(28, 44)
    cx = 14

    # Kinematics based on pose
    bob = 0
    lean = 0
    stride = 0.0
    arm_sw = 0.0
    if pose == 'idle':
        bob = int(round(math.sin(phase * 2.0) * 0.45))
    elif pose == 'walk':
        stride = math.sin(phase)
        bob = -1 if abs(math.cos(phase)) > 0.65 else 0
        arm_sw = -stride
    elif pose == 'run':
        stride = math.sin(phase) * 1.45
        bob = -2 if abs(math.cos(phase)) > 0.55 else 0
        lean = 2
        arm_sw = -stride * 1.2
    elif pose == 'step_down':
        stride = 0.55
        bob = 1
        lean = 1

    # Ground baseline at y=42
    by = 42 + bob

    # --- LEGS & BOOTS ---
    lx_back = cx - 1 - int(round(stride * 3.8))
    lx_front = cx + 1 + int(round(stride * 3.8))
    lift_b = max(0, int(round(math.cos(phase) * (2.5 if pose == 'run' else 1.2)))) if pose in ('walk', 'run') else 0
    lift_f = max(0, int(round(-math.cos(phase) * (2.5 if pose == 'run' else 1.2)))) if pose in ('walk', 'run') else 0

    # Back leg
    _px(spr, lx_back, by - 10 - lift_b, p['pants'], 3, 7)
    _px(spr, lx_back, by - 3 - lift_b, p['boot_d'], 4, 3)
    _px(spr, lx_back + 1, by - 3 - lift_b, p['boot_m'], 2, 1)

    # Front leg
    _px(spr, lx_front, by - 10 - lift_f, p['pants'], 3, 7)
    _px(spr, lx_front + 2, by - 10 - lift_f, p['pants_h'], 1, 6)
    _px(spr, lx_front, by - 3 - lift_f, p['boot_m'], 4, 3)
    _px(spr, lx_front, by - 1 - lift_f, p['boot_d'], 4, 1)

    # --- BACK ARM ---
    ax_b = cx + lean + int(round(-arm_sw * 3.0))
    _px(spr, ax_b, by - 21, p['coat_s'], 3, 8)
    _px(spr, ax_b + 1, by - 13, p['skin_s'], 2, 2)

    # --- OVERSIZED RAINCOAT (signature silhouette) ---
    coat_top = by - 25
    coat_bot = by - 9
    coat_sway = int(round(math.sin(phase * 1.5) * (1.2 if pose == 'run' else 0.5) - wind * 1.5))

    for row in range(coat_top, coat_bot + 1):
        t = (row - coat_top) / max(1.0, float(coat_bot - coat_top))
        x_left = int(round(cx - 5 + lean * (1.0 - t) - t * 2.5 + coat_sway * t))
        x_right = int(round(cx + 4 + lean * (1.0 - t) + t * 2.0 + (1 if pose == 'run' else 0)))
        w = max(4, x_right - x_left + 1)
        _px(spr, x_left, row, p['coat_d'], w, 1)
        # Midtone fill
        _px(spr, x_left + 2, row, p['coat_m'], max(1, w - 3), 1)
        # Rim light on front/back edge
        _px(spr, x_right - 1, row, p['coat_h'], 2, 1)
        _px(spr, x_left, row, p['coat_s'], 1, 1)

    # Coat lapel, pocket & brass buttons
    _px(spr, cx + 2 + lean, by - 22, p['btn'], 1, 1)
    _px(spr, cx + 2 + lean, by - 18, p['btn'], 1, 1)
    _px(spr, cx + 2 + lean, by - 14, p['btn'], 1, 1)
    _px(spr, cx - 2 + lean, by - 15, p['coat_s'], 4, 1)  # pocket flap

    # --- FRONT ARM ---
    ax_f = cx - 1 + lean + int(round(arm_sw * 3.2))
    _px(spr, ax_f, by - 22, p['coat_m'], 3, 8)
    _px(spr, ax_f + 2, by - 22, p['coat_h'], 1, 7)
    _px(spr, ax_f, by - 14, p['skin_m'], 2, 2)
    _px(spr, ax_f + 1, by - 14, p['skin_l'], 1, 1)

    # --- SIGNATURE WARM SCARF + ANIMATED TRAILING TAIL ---
    sy = by - 26
    _px(spr, cx - 4 + lean, sy, p['scarf_d'], 9, 3)
    _px(spr, cx - 3 + lean, sy, p['scarf_m'], 8, 2)
    _px(spr, cx - 1 + lean, sy, p['scarf_h'], 5, 1)
    # Fluttering scarf tail behind neck
    tail_len = 7 if pose == 'run' else 5
    for i in range(tail_len):
        tx = cx - 5 + lean - i
        ty = sy + 1 + int(round(math.sin(phase * 2.2 - i * 0.7) * (1.2 + wind * 0.6) + i * (0.25 if pose != 'run' else -0.15)))
        col = p['scarf_h'] if i % 2 == 0 else p['scarf_m']
        _px(spr, tx, ty, col, 2, 2)
        _px(spr, tx, ty + 1, p['scarf_d'], 1, 1)

    # --- HEAD & EXPRESSIVE FACE ---
    hx = cx - 3 + lean
    hy = by - 36 - (1 if look_up else 0)
    # Neck
    _px(spr, cx - 1 + lean, by - 28, p['skin_s'], 3, 2)
    # Head base
    _px(spr, hx + 1, hy + 2, p['skin_m'], 7, 7)
    _px(spr, hx + 3, hy + 2, p['skin_l'], 5, 6)
    _px(spr, hx + 2, hy + 8, p['skin_s'], 5, 1)  # chin shadow
    # Nose bump on right profile
    _px(spr, hx + 8, hy + 5, p['skin_l'], 1, 2)

    # Eyes
    ey = hy + (4 if look_up else 5)
    if blink:
        _px(spr, hx + 6, ey + 1, p['eye'], 2, 1)
    elif surprised:
        _px(spr, hx + 5, ey, (242, 238, 232), 1, 2)
        _px(spr, hx + 6, ey, p['eye'], 2, 2)
        _px(spr, hx + 7, ey, p['eye_hi'], 1, 1)
        # Subtle parted lips in awe
        _px(spr, hx + 7, hy + 7, p['skin_s'], 1, 1)
    else:
        _px(spr, hx + 6, ey, p['eye'], 2, 2)
        _px(spr, hx + 7, ey, p['eye_hi'], 1, 1)

    # Windswept messy dark hair
    _px(spr, hx, hy, p['hair_d'], 8, 3)
    _px(spr, hx - 1, hy + 1, p['hair_d'], 4, 6)
    _px(spr, hx, hy + 2, p['hair_m'], 4, 4)
    _px(spr, hx + 2, hy, p['hair_m'], 6, 2)
    _px(spr, hx + 4, hy, p['hair_h'], 4, 1)  # crown rim light
    # Front messy bangs
    _px(spr, hx + 6, hy + 2, p['hair_d'], 3, 2)
    _px(spr, hx + 8, hy + 2, p['hair_h'], 1, 1)
    # Fluttering back hair tuft
    tuft_dy = int(round(math.sin(phase * 2.0) * 0.7))
    _px(spr, hx - 2, hy + 3 + tuft_dy, p['hair_d'], 2, 2)
    _px(spr, hx - 3, hy + 4 + tuft_dy, p['hair_m'], 1, 1)

    return spr


def boy_back_sprite(phase=0.0, wind=0.6, lighting='cold'):
    """
    Hand-crafted 28x46 RGBA rear/3-4 walking sprite of the boy for Shot 3.
    Walking away into the misty street; coat billows, scarf streams left, boots alternate.
    """
    p = _palette_boy(lighting)
    spr = new_layer(28, 46)
    cx = 14
    stride = math.sin(phase)
    bob = -1 if abs(math.cos(phase)) > 0.65 else 0
    by = 44 + bob

    # Left & right legs alternating step height
    l_lift = max(0, int(round(stride * 2.4)))
    r_lift = max(0, int(round(-stride * 2.4)))

    # Left leg
    _px(spr, cx - 4, by - 11 - l_lift, p['pants'], 3, 8)
    _px(spr, cx - 4, by - 3 - l_lift, p['boot_d'], 3, 3)
    _px(spr, cx - 3, by - 3 - l_lift, p['boot_m'], 2, 1)
    # Right leg
    _px(spr, cx + 1, by - 11 - r_lift, p['pants'], 3, 8)
    _px(spr, cx + 1, by - 3 - r_lift, p['boot_d'], 3, 3)
    _px(spr, cx + 2, by - 3 - r_lift, p['boot_m'], 2, 1)

    # Swinging sleeves at sides
    l_arm_y = by - 22 + int(round(-stride * 2.0))
    r_arm_y = by - 22 + int(round(stride * 2.0))
    _px(spr, cx - 8, l_arm_y, p['coat_d'], 3, 9)
    _px(spr, cx - 8, l_arm_y, p['coat_h'], 1, 7)  # rim light left
    _px(spr, cx - 7, l_arm_y + 9, p['skin_s'], 2, 2)

    _px(spr, cx + 5, r_arm_y, p['coat_d'], 3, 9)
    _px(spr, cx + 7, r_arm_y, p['coat_h'], 1, 7)  # rim light right
    _px(spr, cx + 5, r_arm_y + 9, p['skin_s'], 2, 2)

    # Oversized raincoat back (flares out toward hem, ripples in wind)
    coat_top = by - 27
    coat_bot = by - 10
    sway = math.sin(phase * 1.4) * 1.4 + wind * 1.6
    for row in range(coat_top, coat_bot + 1):
        t = (row - coat_top) / max(1.0, float(coat_bot - coat_top))
        half_w = int(round(5 + t * 2.8))
        shift = int(round(sway * t * t))
        xl = cx - half_w + shift
        xr = cx + half_w + shift
        w = xr - xl
        _px(spr, xl, row, p['coat_d'], w, 1)
        _px(spr, xl + 2, row, p['coat_m'], max(1, w - 4), 1)
        # Subtle vertical coat fold shadow
        _px(spr, cx - 1 + shift, row, p['coat_s'], 2, 1)
        # Rim highlights along wet shoulders/edges
        _px(spr, xl, row, p['coat_h'], 1, 1)
        _px(spr, xr - 1, row, p['coat_h'], 1, 1)

    # Folded hood collar on upper back
    _px(spr, cx - 4, coat_top, p['coat_m'], 8, 4)
    _px(spr, cx - 3, coat_top + 3, p['coat_s'], 6, 1)
    _px(spr, cx - 4, coat_top, p['coat_h'], 8, 1)

    # Warm scarf draped over collar & fluttering to the right/left in wind
    _px(spr, cx - 4, by - 28, p['scarf_m'], 8, 2)
    _px(spr, cx - 3, by - 28, p['scarf_h'], 6, 1)
    for i in range(7):
        tx = cx + 3 + i
        ty = by - 27 + int(round(math.sin(phase * 2.0 - i * 0.6) * 1.1 + i * 0.45))
        _px(spr, tx, ty, p['scarf_h'] if i < 3 else p['scarf_m'], 2, 2)
        _px(spr, tx, ty + 1, p['scarf_d'], 1, 1)

    # Back of head (dark messy hair with overhead streetlight rim glow!)
    hy = by - 38
    _px(spr, cx - 4, hy + 1, p['hair_d'], 8, 9)
    _px(spr, cx - 3, hy, p['hair_m'], 6, 8)
    _px(spr, cx - 3, hy, p['hair_h'], 6, 1)  # top rim catchlight
    _px(spr, cx - 5, hy + 3, p['hair_d'], 1, 4)
    _px(spr, cx + 4, hy + 3, p['hair_d'], 1, 4)
    # Ears peeking slightly
    _px(spr, cx - 5, hy + 5, p['skin_s'], 1, 2)
    _px(spr, cx + 4, hy + 5, p['skin_s'], 1, 2)
    # Windswept hair strands
    tw = int(round(math.sin(phase * 2.5) * 0.8))
    _px(spr, cx + 4, hy + 2 + tw, p['hair_m'], 2, 1)
    _px(spr, cx - 6, hy + 4 - tw, p['hair_d'], 1, 2)

    return spr


def grandfather_sprite(pose='stand', phase=0.0, lighting='sunset'):
    """
    Hand-crafted 30x50 RGBA pixel sprite of the Grandfather facing LEFT (toward the boy).
    Poses: 'stand', 'wave', 'kneel'
    """
    spr = new_layer(30, 50)
    cx = 15

    # Warm golden-hour grandfather palette
    hair_h = (252, 246, 232)
    hair_m = (212, 206, 202)
    hair_s = (150, 144, 152)
    skin_l = (248, 208, 174)
    skin_m = (218, 168, 134)
    skin_s = (166, 114, 92)
    card_h = (176, 128, 90)
    card_m = (122, 84, 62)
    card_d = (82, 52, 42)
    card_rim = (248, 198, 124)
    shirt = (244, 230, 202)
    pants_m = (64, 58, 68)
    pants_d = (40, 36, 46)
    shoe = (58, 36, 28)

    bob = int(round(math.sin(phase * 1.4) * 0.4))
    by = 48 + bob

    if pose == 'kneel':
        # Kneeling gracefully on right knee, arms open wide toward left to catch Ren!
        # Back kneeling leg
        _px(spr, cx + 1, by - 9, pants_d, 7, 5)
        _px(spr, cx + 6, by - 6, shoe, 4, 4)
        # Front bent knee
        _px(spr, cx - 5, by - 12, pants_m, 6, 4)
        _px(spr, cx - 5, by - 9, pants_d, 4, 7)
        _px(spr, cx - 7, by - 3, shoe, 5, 3)
        # Torso leaning slightly forward-left
        _px(spr, cx - 4, by - 25, card_d, 10, 14)
        _px(spr, cx - 3, by - 25, card_m, 8, 13)
        _px(spr, cx + 4, by - 25, card_rim, 2, 12)  # golden sunset rim on back
        _px(spr, cx - 4, by - 24, shirt, 2, 6)
        # Open welcoming arms reaching left
        _px(spr, cx - 12, by - 22, card_m, 9, 3)
        _px(spr, cx - 12, by - 22, card_h, 8, 1)
        _px(spr, cx - 14, by - 22, skin_l, 2, 3)
        _px(spr, cx - 10, by - 18, card_d, 7, 3)
        _px(spr, cx - 12, by - 18, skin_m, 2, 2)
        # Head tilted gently downward-left with warm smile
        hx, hy = cx - 4, by - 35
        _px(spr, hx, hy + 2, skin_m, 8, 8)
        _px(spr, hx, hy + 2, skin_l, 5, 6)
        _px(spr, hx - 1, hy + 5, skin_l, 1, 2)  # nose
        _px(spr, hx + 1, hy + 5, (32, 24, 30), 2, 1)  # gentle smiling eye
        _px(spr, hx + 1, hy + 4, (255, 242, 200), 2, 1)  # glasses glint
        _px(spr, hx, hy + 7, hair_m, 4, 2)  # soft silver mustache
        _px(spr, hx, hy, hair_h, 8, 3)
        _px(spr, hx + 5, hy + 1, hair_m, 4, 6)
        _px(spr, hx + 7, hy + 1, hair_h, 2, 4)
        return spr

    # Standing / Waving pose
    # Legs
    _px(spr, cx - 3, by - 16, pants_m, 3, 13)
    _px(spr, cx + 1, by - 16, pants_d, 3, 13)
    _px(spr, cx - 5, by - 3, shoe, 5, 3)
    _px(spr, cx, by - 3, shoe, 4, 3)

    # Torso (warm wool cardigan + cream shirt)
    for row in range(by - 33, by - 15):
        _px(spr, cx - 5, row, card_d, 10, 1)
        _px(spr, cx - 4, row, card_m, 8, 1)
        _px(spr, cx + 3, row, card_h, 2, 1)
        _px(spr, cx + 4, row, card_rim, 1, 1)  # sunset rim
    _px(spr, cx - 4, by - 32, shirt, 3, 9)
    _px(spr, cx - 3, by - 28, card_d, 1, 1)  # cardigan button
    _px(spr, cx - 3, by - 24, card_d, 1, 1)

    # Arms
    if pose == 'wave':
        # Right arm raised gently in warm greeting!
        wave_dx = int(round(math.sin(phase * 3.0) * 1.2))
        _px(spr, cx - 8, by - 34, card_m, 4, 4)
        _px(spr, cx - 10 + wave_dx, by - 39, card_h, 3, 6)
        _px(spr, cx - 10 + wave_dx, by - 42, skin_l, 3, 3)
        # Other arm relaxed
        _px(spr, cx + 3, by - 31, card_d, 3, 12)
        _px(spr, cx + 3, by - 19, skin_m, 2, 3)
    else:
        _px(spr, cx - 6, by - 31, card_m, 3, 12)
        _px(spr, cx - 6, by - 19, skin_l, 2, 3)
        _px(spr, cx + 3, by - 31, card_d, 3, 12)
        _px(spr, cx + 3, by - 19, skin_m, 2, 3)

    # Head (facing left toward the train)
    hx, hy = cx - 4, by - 43
    _px(spr, cx - 1, by - 35, skin_s, 3, 2)
    _px(spr, hx, hy + 2, skin_m, 8, 8)
    _px(spr, hx, hy + 2, skin_l, 5, 6)
    _px(spr, hx - 1, hy + 5, skin_l, 1, 2)  # nose
    # Round glasses + warm eyes
    _px(spr, hx + 1, hy + 5, (32, 24, 30), 2, 2)
    _px(spr, hx + 1, hy + 4, (255, 242, 200), 2, 1)
    # Soft white mustache & gentle smile
    _px(spr, hx, hy + 8, hair_m, 4, 1)
    _px(spr, hx + 1, hy + 9, skin_s, 2, 1)
    # Silver hair
    _px(spr, hx, hy, hair_h, 8, 3)
    _px(spr, hx + 5, hy + 1, hair_m, 4, 6)
    _px(spr, hx + 7, hy + 1, hair_h, 2, 5)
    _px(spr, hx + 6, hy + 6, hair_s, 2, 2)
    return spr


def reunion_embrace_sprite(orbit_t=0.5, phase=0.0):
    """
    44x46 RGBA bespoke hero sprite of Grandfather kneeling and embracing the Boy
    tightly under the golden sunset! orbit_t in [0, 1] shifts the slight viewing
    angle as the camera slowly circles them.
    """
    spr = new_layer(44, 46)
    p = _palette_boy('sunset')
    shift = int(round((orbit_t - 0.5) * 6.0))
    cx = 22
    by = 44

    hair_h = (252, 246, 232)
    hair_m = (212, 206, 202)
    skin_l = (248, 208, 174)
    skin_m = (218, 168, 134)
    card_h = (182, 132, 92)
    card_m = (124, 86, 62)
    card_d = (82, 52, 42)
    card_rim = (255, 210, 132)
    pants_d = (44, 38, 50)
    shoe = (58, 36, 28)

    gx = cx + 4 - shift // 2
    bx = cx - 4 + shift // 2

    # Subtle shared breathing motion
    br = int(round(math.sin(phase * 1.2) * 0.45))

    # --- GRANDFATHER KNEELING (RIGHT/CENTER) ---
    _px(spr, gx - 2, by - 9, pants_d, 10, 6)
    _px(spr, gx + 6, by - 6, shoe, 4, 4)
    _px(spr, gx - 4, by - 5, shoe, 4, 3)
    # Torso leaned warmly over the boy
    _px(spr, gx - 4, by - 26 + br, card_d, 11, 18)
    _px(spr, gx - 3, by - 26 + br, card_m, 9, 17)
    _px(spr, gx + 4, by - 26 + br, card_h, 3, 16)
    _px(spr, gx + 6, by - 26 + br, card_rim, 1, 15)  # blazing golden rim
    # Grandfather head resting gently near boy's head
    _px(spr, gx - 3, by - 36 + br, skin_m, 8, 9)
    _px(spr, gx - 3, by - 35 + br, skin_l, 4, 6)
    _px(spr, gx - 2, by - 32 + br, (36, 26, 30), 2, 1)  # eyes softly closed!
    _px(spr, gx - 3, by - 30 + br, hair_m, 4, 2)  # mustache
    _px(spr, gx - 3, by - 38 + br, hair_h, 9, 3)
    _px(spr, gx + 2, by - 36 + br, hair_m, 5, 7)
    _px(spr, gx + 5, by - 36 + br, hair_h, 2, 5)

    # --- BOY PRESSED CLOSE INTO GRANDFATHER'S CHEST (LEFT/CENTER) ---
    # Boy legs/boots standing firmly
    _px(spr, bx - 4, by - 11, p['pants'], 3, 8)
    _px(spr, bx, by - 11, p['pants'], 3, 8)
    _px(spr, bx - 5, by - 3, p['boot_m'], 4, 3)
    _px(spr, bx, by - 3, p['boot_d'], 4, 3)
    # Boy oversized coat
    _px(spr, bx - 6, by - 25 + br, p['coat_d'], 11, 15)
    _px(spr, bx - 5, by - 25 + br, p['coat_m'], 9, 14)
    _px(spr, bx - 6, by - 25 + br, p['coat_h'], 2, 14)  # golden sunset rim on left!
    # Boy's scarf fluttering softly behind in the sunset breeze
    _px(spr, bx - 5, by - 26 + br, p['scarf_m'], 8, 2)
    _px(spr, bx - 5, by - 26 + br, p['scarf_h'], 4, 1)
    for i in range(6):
        ty = by - 25 + br + int(round(math.sin(phase * 1.8 - i * 0.6) * 0.9 + i * 0.4))
        _px(spr, bx - 6 - i, ty, p['scarf_h'] if i < 3 else p['scarf_m'], 2, 2)
    # Boy's arms wrapped around grandfather's back!
    _px(spr, bx + 2, by - 22 + br, p['coat_m'], 8, 3)
    _px(spr, bx + 9, by - 22 + br, p['skin_l'], 2, 2)
    # Boy's head buried happily against grandfather's shoulder
    _px(spr, bx - 3, by - 34 + br, p['hair_d'], 8, 8)
    _px(spr, bx - 2, by - 34 + br, p['hair_m'], 6, 6)
    _px(spr, bx - 3, by - 34 + br, p['hair_h'], 3, 2)  # golden hair highlight
    _px(spr, bx + 3, by - 30 + br, p['skin_l'], 2, 3)

    # --- GRANDFATHER'S ARMS WRAPPED WARMLY AROUND BOY'S BACK ---
    _px(spr, bx - 4, by - 20 + br, card_m, 11, 3)
    _px(spr, bx - 4, by - 20 + br, card_h, 10, 1)
    _px(spr, bx - 6, by - 20 + br, skin_l, 3, 3)  # gentle hand on boy's back!

    return spr


# ==============================================================================
# SHOT 6 MEMORY PASSENGERS (Warm vintage train interior)
# ==============================================================================

def girl_balloon_sprite(turn_t=0.0, phase=0.0):
    """
    Little girl seated on train bench holding a glossy red balloon.
    turn_t=0: gazing slightly forward; turn_t=1: turns toward Ren with a gentle warm smile!
    Returns 34x58 RGBA sprite (tall to hold floating balloon above her).
    """
    spr = new_layer(34, 58)
    cx = 17
    by = 56
    br = int(round(math.sin(phase * 1.5) * 0.35))

    # Red balloon floating gently on string!
    bx = cx + 7 + int(round(math.sin(phase * 1.4) * 1.5))
    b_y = 11 + int(round(math.cos(phase * 1.1) * 1.2))
    # Balloon string
    draw_line(spr, bx, b_y + 7, cx + 4, by - 16, (235, 220, 200, 220))
    # Glossy red balloon
    draw_ellipse(spr, bx, b_y, 6, 7, (176, 32, 46, 255))
    draw_ellipse(spr, bx - 1, b_y - 1, 5, 6, (226, 52, 66, 255))
    _px(spr, bx - 3, b_y - 4, (255, 168, 174), 2, 2)
    _px(spr, bx - 3, b_y - 4, (255, 232, 236), 1, 1)
    _px(spr, bx, b_y + 7, (176, 32, 46), 1, 1)

    # Legs dangling slightly above carriage floor
    _px(spr, cx - 3, by - 9, (242, 212, 184), 2, 6)
    _px(spr, cx + 1, by - 9, (242, 212, 184), 2, 6)
    _px(spr, cx - 4, by - 3, (96, 36, 44), 3, 2)
    _px(spr, cx + 1, by - 3, (96, 36, 44), 3, 2)

    # Yellow sundress with warm shading
    _px(spr, cx - 5, by - 22 + br, (198, 144, 56), 10, 14)
    _px(spr, cx - 4, by - 22 + br, (238, 194, 88), 8, 13)
    _px(spr, cx - 4, by - 22 + br, (255, 230, 142), 2, 12)  # warm lamp rim
    # Collar
    _px(spr, cx - 3, by - 23 + br, (252, 244, 228), 6, 2)
    # Right hand holding balloon string
    _px(spr, cx + 3, by - 19 + br, (246, 210, 180), 3, 3)

    # Head + dark bob hair + red ribbon
    hy = by - 33 + br
    _px(spr, cx - 5, hy, (34, 24, 34), 10, 10)  # bob hair back
    _px(spr, cx - 4, hy + 2, (248, 214, 186), 8, 8)  # face
    _px(spr, cx - 4, hy + 2, (255, 228, 200), 4, 6)  # warm lit cheek
    # Hair bangs & red ribbon
    _px(spr, cx - 5, hy, (56, 38, 48), 10, 3)
    _px(spr, cx - 5, hy + 3, (34, 24, 34), 2, 6)
    _px(spr, cx + 3, hy + 3, (34, 24, 34), 2, 6)
    _px(spr, cx - 3, hy - 1, (226, 52, 66), 3, 2)  # red hair ribbon!

    # Facial features shift subtly as she turns toward camera/boy and smiles!
    if turn_t < 0.45:
        # Looking slightly left/sideways
        _px(spr, cx - 3, hy + 5, (28, 20, 26), 1, 2)
        _px(spr, cx + 0, hy + 5, (28, 20, 26), 1, 2)
        _px(spr, cx - 1, hy + 8, (186, 122, 108), 2, 1)
    else:
        # Turned directly toward Ren with gentle eyes & warm smile!
        _px(spr, cx - 3, hy + 5, (28, 20, 26), 2, 2)
        _px(spr, cx - 2, hy + 5, (255, 246, 228), 1, 1)
        _px(spr, cx + 1, hy + 5, (28, 20, 26), 2, 2)
        _px(spr, cx + 2, hy + 5, (255, 246, 228), 1, 1)
        # Rosy blush
        _px(spr, cx - 4, hy + 7, (238, 152, 146), 1, 1)
        _px(spr, cx + 3, hy + 7, (238, 152, 146), 1, 1)
        # Warm gentle smile
        _px(spr, cx - 2, hy + 8, (176, 86, 82), 4, 1)
        if turn_t > 0.75:
            _px(spr, cx - 1, hy + 9, (250, 232, 220), 2, 1)

    return spr


def old_man_newspaper_sprite(phase=0.0):
    """Seated elderly passenger reading a newspaper in warm light (32x46 RGBA)."""
    spr = new_layer(32, 46)
    cx, by = 16, 44
    rustle = int(round(math.sin(phase * 1.2) * 0.5))
    # Trousers & shoes
    _px(spr, cx - 5, by - 12, (42, 38, 44), 10, 9)
    _px(spr, cx - 5, by - 3, (32, 22, 20), 4, 3)
    _px(spr, cx + 1, by - 3, (32, 22, 20), 4, 3)
    # Tweed coat
    _px(spr, cx - 7, by - 28, (88, 70, 56), 14, 17)
    _px(spr, cx - 6, by - 28, (118, 94, 72), 11, 15)
    # Head + flat cap
    _px(spr, cx - 4, by - 38, (228, 184, 154), 8, 9)
    _px(spr, cx - 5, by - 41, (72, 58, 48), 10, 4)
    _px(spr, cx - 6, by - 38, (54, 42, 36), 12, 1)
    # Glasses glint looking down at paper
    _px(spr, cx - 2, by - 34, (255, 240, 198), 2, 1)
    _px(spr, cx + 1, by - 34, (255, 240, 198), 2, 1)
    # Open broadsheet newspaper held in hands
    ny = by - 28 + rustle
    _px(spr, cx - 10, ny, (226, 212, 184), 20, 13)
    _px(spr, cx - 9, ny + 1, (242, 232, 206), 8, 11)
    _px(spr, cx + 1, ny + 1, (214, 198, 168), 8, 11)
    _px(spr, cx, ny, (158, 140, 116), 1, 13)  # fold crease
    # Tiny pixel newspaper columns
    for r in range(ny + 2, ny + 11, 2):
        _px(spr, cx - 8, r, (132, 120, 106), 6, 1)
        _px(spr, cx + 2, r, (124, 112, 98), 6, 1)
    # Hands gripping edges
    _px(spr, cx - 11, ny + 5, (232, 188, 156), 2, 3)
    _px(spr, cx + 9, ny + 5, (216, 172, 142), 2, 3)
    return spr


def window_woman_sprite(phase=0.0):
    """Seated woman gazing pensively out the rainy train window (28x44 RGBA)."""
    spr = new_layer(28, 44)
    cx, by = 14, 42
    br = int(round(math.sin(phase * 1.1) * 0.35))
    # Natural forest-green wool coat & skirt
    _px(spr, cx - 6, by - 26 + br, (36, 72, 52), 12, 22)
    _px(spr, cx - 5, by - 26 + br, (52, 98, 68), 9, 20)
    _px(spr, cx + 3, by - 26 + br, (86, 138, 96), 2, 18)  # window rim highlight
    # Cream scarf
    _px(spr, cx - 4, by - 27 + br, (236, 216, 188), 8, 3)
    # Hand resting near chin
    _px(spr, cx + 2, by - 29 + br, (246, 210, 186), 2, 3)
    # Head facing right toward window
    hy = by - 37 + br
    _px(spr, cx - 3, hy + 2, (244, 206, 182), 7, 8)
    _px(spr, cx + 4, hy + 5, (244, 206, 182), 1, 2)  # delicate nose profile
    _px(spr, cx + 2, hy + 5, (32, 22, 28), 1, 2)  # pensive eye
    # Auburn hair & soft bun at back
    _px(spr, cx - 4, hy, (92, 42, 34), 8, 4)
    _px(spr, cx - 5, hy + 2, (74, 32, 28), 4, 6)
    _px(spr, cx - 7, hy + 3, (112, 54, 42), 3, 4)  # hair bun
    _px(spr, cx + 1, hy, (148, 82, 62), 3, 1)  # catchlight
    return spr


# ==============================================================================
# HERO PROPS: VINTAGE RAILWAY TICKET & DETAILED PIXEL LOCOMOTIVE
# ==============================================================================

def draw_vintage_ticket_closeup(img, cx, cy, flip_progress=0.0, glow=0.6, text_reveal=0.0, scale=1.0):
    """
    Exquisite macro pixel-art close-up of the glowing old railway ticket (Shot 2).
    flip_progress in [0, 1]: 0=front (unreadable smudged destination), 0.5=edge-on, 1=back ("Come home.")
    """
    angle = flip_progress * math.pi
    cos_a = math.cos(angle)
    vis_w = max(4, int(round(abs(cos_a) * 196 * scale)))
    h = int(round(98 * scale))
    showing_back = cos_a < 0

    x0 = int(round(cx - vis_w / 2))
    y0 = int(round(cy - h / 2))

    # Warm ethereal glow halo behind the ticket
    add_pixel_glow(img, cx, cy, int(135 * scale), (255, 214, 130), strength=0.38 * glow, dither=True)
    add_pixel_glow(img, cx, cy, int(85 * scale), (255, 240, 190), strength=0.30 * glow, dither=True)

    # Drop shadow
    fill_rect(img, x0 + 4, y0 + 5, vis_w, h, (16, 12, 18))

    # Render ticket onto an unflipped crisp 196x98 buffer, then nearest-neighbor squash horizontally!
    tw, th = 196, 98
    buf = np.zeros((th, tw, 3), dtype=np.uint8)
    # Aged cream paper base with subtle pixel-grain weathering
    paper_base = (228, 208, 168)
    paper_dark = (204, 182, 140)
    paper_edge = (164, 138, 100)
    ink_dark = (48, 36, 32)
    ink_mid = (96, 74, 58)
    gold_ink = (182, 122, 48)

    buf[:, :] = paper_base
    # Subtle weathered border & paper grain
    rng = np.random.default_rng(77 if not showing_back else 88)
    noise = rng.random((th, tw))
    buf[noise < 0.08] = paper_dark
    buf[noise > 0.96] = (242, 226, 190)

    # Beveled ticket edges
    draw_rect_outline(buf, 0, 0, tw, th, paper_edge, 2)
    draw_rect_outline(buf, 5, 5, tw - 10, th - 10, ink_mid, 1)
    draw_rect_outline(buf, 7, 7, tw - 14, th - 14, gold_ink, 1)

    # Classic semicircular railway conductor punch-notches on left & right!
    notch_col = (26, 20, 24)  # masked out on blit
    mask = np.ones((th, tw), dtype=bool)
    yy, xx = np.mgrid[0:th, 0:tw]
    mask &= ((xx - 0) ** 2 + (yy - th // 2) ** 2) > 10 ** 2
    mask &= ((xx - (tw - 1)) ** 2 + (yy - th // 2) ** 2) > 10 ** 2
    # Corner bevel clips
    mask[0:3, 0:3] = False
    mask[0:3, tw - 3:tw] = False
    mask[th - 3:th, 0:3] = False
    mask[th - 3:th, tw - 3:tw] = False

    if not showing_back:
        # FRONT OF TICKET
        draw_pixel_text(buf, "IMPERIAL NIGHT RAIL", tw // 2, 13, ink_dark, scale=1, spacing=1, center=True)
        fill_rect(buf, 18, 23, tw - 36, 1, ink_mid)
        fill_rect(buf, 18, 25, tw - 36, 1, gold_ink)

        draw_pixel_text(buf, "DEST:", 22, 34, ink_mid, scale=1)
        # Unreadable weathered/smudged destination ink!
        smudge_x = 58
        for sx in range(smudge_x, 166):
            for sy in range(32, 46):
                v = math.sin(sx * 0.35) * math.cos(sy * 0.5) + rng.random() * 0.7
                if v > 0.65:
                    buf[sy, sx] = ink_dark
                elif v > 0.35:
                    buf[sy, sx] = ink_mid
                elif v > 0.12:
                    buf[sy, sx] = (176, 152, 118)

        # Today's date & midnight time clearly readable!
        fill_rect(buf, 18, 54, tw - 36, 1, ink_mid)
        draw_pixel_text(buf, "DATE: NOV 28", 22, 62, ink_dark, scale=1)
        draw_pixel_text(buf, "23:59", 142, 62, (164, 42, 38), scale=1)
        draw_pixel_text(buf, "ONE WAY  •  NO. 0000", tw // 2, 78, ink_mid, scale=1, center=True)

        # Perforated tear line on right
        for py in range(10, th - 10, 4):
            fill_rect(buf, tw - 24, py, 1, 2, paper_edge)
    else:
        # BACK OF TICKET — handwritten glowing message "Come home."
        # Subtle vintage ornamental corners
        for cx_c, cy_c in [(14, 14), (tw - 18, 14), (14, th - 18), (tw - 18, th - 18)]:
            fill_rect(buf, cx_c, cy_c, 4, 4, gold_ink)
            fill_rect(buf, cx_c + 1, cy_c + 1, 2, 2, paper_base)
        # Subtle faint watermark line
        fill_rect(buf, 34, 64, tw - 68, 1, (194, 170, 132))
        if text_reveal > 0.01:
            msg = "Come home."
            n_chars = max(1, int(round(text_reveal * len(msg))))
            shown = msg[:n_chars]
            # Warm sepia-gold glowing ink
            ink_c = (
                int(lerp(132, 62, min(1.0, text_reveal * 1.4))),
                int(lerp(88, 38, min(1.0, text_reveal * 1.4))),
                int(lerp(56, 30, min(1.0, text_reveal * 1.4))),
            )
            # Soft golden halo behind ink letters
            draw_pixel_text(buf, shown, tw // 2 - 1, 38, (255, 232, 168), scale=2, spacing=1, center=True, script=True)
            draw_pixel_text(buf, shown, tw // 2, 37, ink_c, scale=2, spacing=1, center=True, script=True)

    # Nearest-neighbor resample buf & mask into (h, vis_w)
    ix = np.linspace(0, tw - 1, vis_w).astype(np.int32)
    iy = np.linspace(0, th - 1, h).astype(np.int32)
    scaled_buf = buf[iy][:, ix]
    scaled_mask = mask[iy][:, ix]

    # Subtle shading near edge-on flip
    shade = 0.55 + 0.45 * abs(cos_a)
    scaled_buf = np.clip(scaled_buf.astype(np.float32) * shade, 0, 255).astype(np.uint8)

    # Blit with punch-notch mask
    dh, dw = img.shape[:2]
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(dw, x0 + vis_w)
    dy1 = min(dh, y0 + h)
    if dx0 < dx1 and dy0 < dy1:
        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        m = scaled_mask[sy0:sy1, sx0:sx1]
        img[dy0:dy1, dx0:dx1][m] = scaled_buf[sy0:sy1, sx0:sx1][m]


def draw_train_side(img, x, y_rail, wheel_phase=0.0, num_cars=3, warm_glow=True, scale=1, door_open=0.0):
    """
    Draw a detailed 16-bit side-view vintage locomotive + glowing golden passenger cars.
    y_rail is the top surface of the railway tracks.
    x is the front nose of the locomotive (train travels RIGHT-to-LEFT or LEFT-to-RIGHT: here facing RIGHT).
    """
    s = scale
    # Natural heritage railway colors (British/Japanese forest green, warm burgundy, brass)
    iron_d = (28, 42, 34)
    iron_m = (44, 68, 52)
    iron_h = (84, 114, 88)
    brass = (218, 170, 78)
    brass_h = (254, 224, 134)
    gold_w = (255, 226, 134)
    gold_c = (255, 248, 208)
    burgundy = (124, 42, 42)
    burg_h = (164, 58, 54)

    # Draw passenger cars behind locomotive (to the left of x)
    car_w = 108 * s
    car_h = 34 * s
    gap = 4 * s

    for ci in range(num_cars):
        cx = int(x - (ci + 1) * (car_w + gap) - 68 * s)
        cy = int(y_rail - car_h - 6 * s)
        if cx + car_w < -20 or cx > img.shape[1] + 20:
            continue

        # Undercarriage & bogies
        fill_rect(img, cx + 6 * s, y_rail - 7 * s, car_w - 12 * s, 4 * s, (12, 16, 26))
        for wx in [cx + 16 * s, cx + 28 * s, cx + car_w - 28 * s, cx + car_w - 16 * s]:
            draw_circle(img, wx, y_rail - 3 * s, 3 * s, iron_m, outline=iron_h)
            sp_x = int(round(math.cos(wheel_phase) * 2 * s))
            sp_y = int(round(math.sin(wheel_phase) * 2 * s))
            draw_line(img, wx - sp_x, y_rail - 3 * s - sp_y, wx + sp_x, y_rail - 3 * s + sp_y, brass)

        # Car body (dark heritage blue-iron + burgundy waist stripe + brass trim)
        fill_rect(img, cx, cy, car_w, car_h, iron_d)
        fill_rect(img, cx + s, cy + 2 * s, car_w - 2 * s, car_h - 4 * s, iron_m)
        fill_rect(img, cx, cy + car_h - 10 * s, car_w, 7 * s, burgundy)
        fill_rect(img, cx, cy + car_h - 11 * s, car_w, s, brass)
        fill_rect(img, cx, cy + car_h - 3 * s, car_w, s, brass)
        # Curved clerestory roof
        fill_rect(img, cx - 2 * s, cy - 3 * s, car_w + 4 * s, 4 * s, iron_d)
        fill_rect(img, cx + 6 * s, cy - 5 * s, car_w - 12 * s, 2 * s, iron_h)

        # Warm glowing arched windows!
        for wi in range(5):
            wx = cx + 8 * s + wi * 18 * s
            wy = cy + 6 * s
            ww = 13 * s
            wh = 14 * s
            if ci == 0 and wi == 2 and door_open > 0.02:
                # Sliding double passenger doors on car 0!
                fill_rect(img, wx - 2 * s, wy - s, ww + 4 * s, car_h - 8 * s, gold_w)
                fill_rect(img, wx, wy, ww, car_h - 10 * s, gold_c)
                slide = int(round(door_open * 7 * s))
                # Left & right sliding panels
                pw = max(1, 7 * s - slide)
                fill_rect(img, wx - 2 * s, wy - s, pw, car_h - 8 * s, iron_m)
                fill_rect(img, wx + ww + 2 * s - pw, wy - s, pw, car_h - 8 * s, iron_m)
                if warm_glow:
                    add_pixel_glow(img, wx + ww // 2, wy + wh // 2, 34 * s, (255, 206, 112), strength=0.45 * door_open)
            else:
                fill_rect(img, wx - s, wy - s, ww + 2 * s, wh + 2 * s, brass)
                fill_rect(img, wx, wy, ww, wh, gold_w)
                fill_rect(img, wx + s, wy + s, ww - 2 * s, wh - 4 * s, gold_c)
                # Subtle passenger silhouette inside some windows
                if (ci + wi) % 2 == 0:
                    fill_rect(img, wx + 4 * s, wy + 7 * s, 4 * s, 7 * s, (158, 92, 54))
                    fill_rect(img, wx + 5 * s, wy + 4 * s, 3 * s, 3 * s, (158, 92, 54))
                if warm_glow:
                    add_pixel_glow(img, wx + ww // 2, wy + wh // 2, 18 * s, (255, 198, 98), strength=0.22)

        # Coupler between cars
        fill_rect(img, cx + car_w, y_rail - 10 * s, gap, 3 * s, iron_d)

    # --- LEAD VINTAGE LOCOMOTIVE ---
    lx = int(x - 68 * s)
    ly = int(y_rail - 40 * s)
    if lx + 74 * s >= -20 and lx <= img.shape[1] + 20:
        # Cab (rear of loco)
        fill_rect(img, lx, ly, 24 * s, 34 * s, iron_d)
        fill_rect(img, lx + s, ly + 2 * s, 22 * s, 30 * s, iron_m)
        fill_rect(img, lx - 2 * s, ly - 3 * s, 28 * s, 4 * s, iron_h)
        # Warm glowing engineer cab window
        fill_rect(img, lx + 5 * s, ly + 6 * s, 12 * s, 11 * s, brass)
        fill_rect(img, lx + 6 * s, ly + 7 * s, 10 * s, 9 * s, gold_w)
        # Cylindrical boiler
        fill_rect(img, lx + 24 * s, ly + 8 * s, 40 * s, 22 * s, iron_d)
        fill_rect(img, lx + 24 * s, ly + 10 * s, 40 * s, 16 * s, iron_m)
        fill_rect(img, lx + 24 * s, ly + 11 * s, 40 * s, 3 * s, iron_h)  # specular boiler sheen
        # Brass boiler bands
        for bx_off in [32, 44, 56]:
            fill_rect(img, lx + bx_off * s, ly + 8 * s, 2 * s, 22 * s, brass)
        # Steam dome & tall smokestack
        fill_rect(img, lx + 35 * s, ly + 3 * s, 8 * s, 6 * s, iron_m)
        fill_rect(img, lx + 36 * s, ly + 2 * s, 6 * s, 2 * s, brass)
        fill_rect(img, lx + 53 * s, ly - 2 * s, 7 * s, 11 * s, iron_d)
        fill_rect(img, lx + 51 * s, ly - 4 * s, 11 * s, 3 * s, brass)
        # Nose headlight
        fill_rect(img, lx + 64 * s, ly + 11 * s, 5 * s, 6 * s, brass)
        fill_rect(img, lx + 67 * s, ly + 12 * s, 3 * s, 4 * s, (255, 250, 225))
        if warm_glow:
            add_pixel_glow(img, lx + 69 * s, ly + 14 * s, 26 * s, (255, 240, 188), strength=0.55)
        # Cowcatcher
        draw_polygon(img, [
            (lx + 62 * s, y_rail - 10 * s),
            (lx + 74 * s, y_rail - 2 * s),
            (lx + 62 * s, y_rail - 2 * s),
        ], iron_m)
        # Driving wheels + animated steel coupling rod!
        wheel_xs = [lx + 14 * s, lx + 32 * s, lx + 46 * s, lx + 58 * s]
        for wi, wx in enumerate(wheel_xs):
            r = 6 * s if wi in (1, 2) else 4 * s
            draw_circle(img, wx, y_rail - r, r, iron_d, outline=iron_h)
            draw_circle(img, wx, y_rail - r, max(1, r - 2 * s), burgundy)
        # Coupling rod connecting big wheels
        rod_dx = int(round(math.cos(wheel_phase) * 3 * s))
        rod_dy = int(round(math.sin(wheel_phase) * 3 * s))
        draw_line(img, lx + 32 * s + rod_dx, y_rail - 6 * s + rod_dy,
                  lx + 58 * s + rod_dx, y_rail - 4 * s + rod_dy, brass_h, thickness=max(1, 2 * s))
