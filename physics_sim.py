"""
physics_sim.py — Deterministic Multi-Body, Cloth, Suspension, Fluid & Environmental Physics Engine
Fixed-timestep physics simulation decoupled from pixel-art rendering.
Provides:
  - WindField: spatially & temporally coherent gusts
  - VerletChain: inertia-preserving cloth, scarf, hair, ivy & tethers
  - LocomotionBody: zero-foot-sliding grounded walk/run/stop/jump kinematics
  - TrainPhysicsBody: mass, braking friction, spring-damper pitch/heave suspension & wheel-locked rotation
  - BallisticSparkSystem: gravity + ground-bounce restitution + tangential friction sparks
  - SteamPlumeSystem: pressure jet velocity, buoyancy, air drag, wind advection & dispersion
  - RainAndRippleSystem: ballistic gravity droplets, surface impact splashes & expanding water ripples
  - AerodynamicPetalSystem: wind-detached leaves/petals with lift, drag, flutter & ground settling
  - BalloonPendulum: buoyant helium balloon tethered with spring-damped sway
"""

import math
import numpy as np


class WindField:
    """Spatially and temporally coherent environmental wind field with realistic gusts."""
    def __init__(self, base_vx=18.0, gust_amp=22.0, freq=0.65, seed=1):
        self.base_vx = float(base_vx)
        self.gust_amp = float(gust_amp)
        self.freq = float(freq)
        self.seed = float(seed)

    def sample(self, x, y, t):
        """Return (wx, wy) wind velocity in px/sec at world (x, y) and time t."""
        g1 = math.sin(t * self.freq * 2.1 + x * 0.012 + self.seed)
        g2 = math.sin(t * self.freq * 4.7 - x * 0.021 + y * 0.015 + self.seed * 1.9) * 0.45
        g3 = math.cos(t * self.freq * 1.1 + y * 0.008) * 0.35
        gust = max(0.0, g1 + g2 + 0.35) ** 1.35 * self.gust_amp
        wx = self.base_vx + gust + g3 * (self.gust_amp * 0.3)
        wy = math.sin(t * self.freq * 3.1 + x * 0.02 + self.seed) * (self.gust_amp * 0.16)
        return wx, wy


class VerletChain:
    """
    Multi-node Verlet rope/cloth simulator for scarves, coat hems, hair strands & hanging ivy.
    Preserves true momentum & inertia: when the anchor accelerates or brakes suddenly,
    trailing nodes lag behind or whip forward naturally before settling!
    """
    def __init__(self, x0, y0, n_nodes=6, seg_len=2.2, gravity=110.0, drag=0.92, wind_scale=0.55):
        self.n = n_nodes
        self.seg_len = float(seg_len)
        self.gravity = float(gravity)
        self.drag = float(drag)
        self.wind_scale = float(wind_scale)
        self.x = np.array([x0 - i * seg_len for i in range(n_nodes)], dtype=np.float64)
        self.y = np.array([y0 + i * 0.4 for i in range(n_nodes)], dtype=np.float64)
        self.px = self.x.copy()
        self.py = self.y.copy()

    def reset(self, x0, y0, dir_x=-1.0):
        for i in range(self.n):
            self.x[i] = x0 + dir_x * i * self.seg_len
            self.y[i] = y0 + i * 0.35
        self.px[:] = self.x
        self.py[:] = self.y

    def step(self, anchor_x, anchor_y, dt, wind_field=None, t=0.0, substeps=3, extra_vx=0.0):
        sub_dt = dt / float(substeps)
        dt2 = sub_dt * sub_dt
        for _ in range(substeps):
            # Pin node 0 to anchor (preserving implicit velocity of free nodes!)
            self.x[0] = anchor_x
            self.y[0] = anchor_y
            self.px[0] = anchor_x
            self.py[0] = anchor_y

            for i in range(1, self.n):
                vx = (self.x[i] - self.px[i]) * self.drag
                vy = (self.y[i] - self.py[i]) * self.drag
                self.px[i] = self.x[i]
                self.py[i] = self.y[i]

                wx, wy = (0.0, 0.0)
                if wind_field is not None:
                    wx, wy = wind_field.sample(self.x[i], self.y[i], t)
                # Wind + relative airflow drag + gravity
                ax = (wx + extra_vx) * self.wind_scale * 4.2
                ay = self.gravity + wy * self.wind_scale * 2.5
                self.x[i] += vx + ax * dt2
                self.y[i] += vy + ay * dt2

            # Iterative distance constraints
            for _it in range(4):
                self.x[0] = anchor_x
                self.y[0] = anchor_y
                for i in range(1, self.n):
                    dx = self.x[i] - self.x[i - 1]
                    dy = self.y[i] - self.y[i - 1]
                    dist = math.hypot(dx, dy) + 1e-9
                    diff = (dist - self.seg_len) / dist
                    if i == 1:
                        self.x[i] -= dx * diff
                        self.y[i] -= dy * diff
                    else:
                        self.x[i - 1] += dx * diff * 0.35
                        self.y[i - 1] += dy * diff * 0.35
                        self.x[i] -= dx * diff * 0.65
                        self.y[i] -= dy * diff * 0.65


class LocomotionBody:
    """
    Physically grounded character locomotion controller.
    Guarantees ZERO foot sliding by locking gait stride phase strictly to linear ground travel!
    Models anticipation crouch, smooth acceleration, gravity/landing compression,
    braking lean & deceleration, and natural momentum settle.
    """
    def __init__(self, x=0.0, ground_y=200.0, stride_len=28.0, gravity=480.0):
        self.x = float(x)
        self.y = float(ground_y)
        self.ground_y = float(ground_y)
        self.vx = 0.0
        self.vy = 0.0
        self.ax = 0.0
        self.stride_len = float(stride_len)
        self.gravity = float(gravity)
        self.gait_phase = 0.0   # radians; 2*pi = full 2-step stride = stride_len px
        self.facing = 1         # +1 right, -1 left
        self.lean = 0.0         # forward/backward torso lean in radians
        self.crouch = 0.0       # vertical knee compression (px, >0 = crouched)
        self.crouch_v = 0.0     # spring-damper velocity for knee bounce on landing/stop
        self.grounded = True
        self.just_stepped_side = 0  # +1 right foot hit, -1 left foot hit, 0 none
        self._last_half_step = 0

    def step(self, target_vx, dt, max_accel=220.0, max_decel=280.0, ground_y=None):
        """Advance physics by dt towards target_vx with real acceleration/friction & spring knees."""
        if ground_y is not None:
            self.ground_y = float(ground_y)

        # Horizontal acceleration vs braking friction
        dv = target_vx - self.vx
        if abs(target_vx) > abs(self.vx):
            lim = max_accel * dt
        else:
            lim = max_decel * dt
        prev_vx = self.vx
        if abs(dv) <= lim:
            self.vx = target_vx
        else:
            self.vx += math.copysign(lim, dv)
        self.ax = (self.vx - prev_vx) / max(1e-6, dt)

        # Update horizontal displacement
        dx = self.vx * dt
        self.x += dx
        if abs(self.vx) > 2.0:
            self.facing = 1 if self.vx > 0 else -1

        # Vertical gravity & ground collision with landing knee compression!
        if not self.grounded or self.y < self.ground_y or self.vy < 0.0:
            self.vy += self.gravity * dt
            self.y += self.vy * dt
            if self.y >= self.ground_y:
                impact_v = max(0.0, self.vy)
                self.y = self.ground_y
                self.vy = 0.0
                self.grounded = True
                # Knee compression absorbs vertical landing impact!
                self.crouch_v += min(55.0, impact_v * 0.28)
        else:
            self.y = self.ground_y
            self.vy = 0.0

        # Spring-damper knee crouch recovery
        k_knee = 140.0
        c_knee = 16.0
        f_knee = -k_knee * self.crouch - c_knee * self.crouch_v
        self.crouch_v += f_knee * dt
        self.crouch = max(0.0, min(6.0, self.crouch + self.crouch_v * dt))

        # STRICT ZERO-FOOT-SLIDING GAIT PHASE LOCK!
        self.just_stepped_side = 0
        if self.grounded and abs(dx) > 1e-4:
            self.gait_phase += (abs(dx) / self.stride_len) * 2.0 * math.pi
            half_step = int(math.floor(self.gait_phase / math.pi))
            if half_step != self._last_half_step:
                self._last_half_step = half_step
                self.just_stepped_side = 1 if (half_step % 2 == 0) else -1
        elif self.grounded and abs(self.vx) < 2.0:
            # Smoothly settle standing legs to neutral stance when completely stopped
            rem = self.gait_phase % math.pi
            if rem > 0.05 and rem < math.pi - 0.05:
                target_rem = 0.0 if rem < math.pi * 0.5 else math.pi
                self.gait_phase += (target_rem - rem) * min(1.0, dt * 8.0)

        # Torso lean: forward proportional to speed + acceleration inertia (leans BACK when braking!)
        target_lean = (self.vx / 135.0) * 0.24 + (self.ax / 280.0) * 0.14
        target_lean = max(-0.22, min(0.34, target_lean))
        self.lean += (target_lean - self.lean) * min(1.0, dt * 10.0)

    def launch_step_down(self, vx, vy=-28.0):
        """Physical hop/step down from train doorway onto platform."""
        self.vx = float(vx)
        self.vy = float(vy)
        self.grounded = False


class TrainPhysicsBody:
    """
    Heavy vintage locomotive physics:
      - Real velocity, mass, progressive braking friction deceleration
      - Damped harmonic suspension (vertical heave + forward braking pitch dip & stop jolt rebound!)
      - Wheel rotation angle strictly coupled to ground distance traveled (d_theta = dx / R)
      - Track rail-joint subtle periodic vertical impulse while rolling
    """
    def __init__(self, x0, v0, target_stop_x, wheel_radius=9.0):
        self.x = float(x0)
        self.v = float(v0)
        self.target_stop_x = float(target_stop_x)
        self.wheel_radius = float(wheel_radius)
        self.wheel_angle = 0.0
        self.brake_force = 0.0   # normalized [0..1]
        self.stopped = False

        # Heavy leaf-spring bogie suspension (heave in px, pitch in rad)
        self.heave = 0.0
        self.heave_v = 0.0
        self.pitch = 0.0
        self.pitch_v = 0.0
        self._dist_since_joint = 0.0

    def step(self, dt, substeps=4):
        sub_dt = dt / float(substeps)
        for _ in range(substeps):
            dist_rem = self.target_stop_x - self.x
            direction = 1.0 if dist_rem >= 0 else -1.0
            abs_rem = abs(dist_rem)

            if not self.stopped:
                # Compute smooth physical deceleration to halt cleanly at target_stop_x
                # v^2 = 2 * a * d  =>  a_req = v^2 / (2 * d)
                if abs_rem < 0.8 and abs(self.v) < 6.0:
                    # Final brake lock! Heavy forward pitch impulse & suspension rebound jolt!
                    lock_impulse = abs(self.v) * 0.025 + 0.14
                    self.pitch_v += lock_impulse * (1.0 if self.v >= 0 else -1.0)
                    self.heave_v += 4.2
                    self.x = self.target_stop_x
                    self.v = 0.0
                    self.brake_force = 0.0
                    self.stopped = True
                else:
                    a_req = (self.v * self.v) / max(1.0, 2.0 * abs_rem)
                    # Clamp realistic iron-on-steel friction deceleration
                    a_brake = min(145.0, max(12.0, a_req))
                    # Only engage heavy brakes once within stopping distance
                    if abs_rem < (self.v * self.v) / 68.0 + 18.0:
                        self.brake_force = min(1.0, a_brake / 85.0)
                        sign_v = 1.0 if self.v >= 0 else -1.0
                        self.v -= sign_v * a_brake * sub_dt
                        if self.v * direction < 0:
                            self.v = direction * 0.5
                    else:
                        self.brake_force = 0.0

                    dx = self.v * sub_dt
                    self.x += dx
                    # Exact no-slip wheel rotation!
                    self.wheel_angle += dx / max(1.0, self.wheel_radius)

                    # Subtle rail-joint track bump impulse every ~48px of rolling travel
                    self._dist_since_joint += abs(dx)
                    if self._dist_since_joint >= 48.0:
                        self._dist_since_joint -= 48.0
                        self.heave_v += min(6.5, abs(self.v) * 0.06)
                        self.pitch_v += min(0.05, abs(self.v) * 0.0004)

            # Spring-damper bogie suspension integration (heavy iron mass, realistic bounce & settle!)
            # Forward braking torque pitches the nose slightly down proportional to brake_force
            target_pitch = self.brake_force * 0.032 * (1.0 if self.v >= 0 else -1.0)
            k_p, c_p = 52.0, 6.2
            self.pitch_v += (-k_p * (self.pitch - target_pitch) - c_p * self.pitch_v) * sub_dt
            self.pitch += self.pitch_v * sub_dt

            k_h, c_h = 68.0, 7.5
            self.heave_v += (-k_h * self.heave - c_h * self.heave_v) * sub_dt
            self.heave += self.heave_v * sub_dt


class BallisticSparkSystem:
    """Physically simulated steel braking sparks with gravity, drag, and wet-ground bounce restitution."""
    def __init__(self, seed=505):
        self.rng = np.random.default_rng(seed)
        self.particles = []  # [x, y, vx, vy, age, life, bright]

    def emit(self, x, y, count, dir_vx=-1.0, speed_scale=1.0):
        for _ in range(count):
            spd = self.rng.uniform(45.0, 145.0) * speed_scale
            ang = self.rng.uniform(-0.85, -0.10)  # upward-backward spray cone
            vx = dir_vx * math.cos(ang) * spd + self.rng.uniform(-18, 18)
            vy = math.sin(ang) * spd - self.rng.uniform(10, 35)
            life = self.rng.uniform(0.28, 0.72)
            self.particles.append([float(x), float(y), vx, vy, 0.0, life, float(self.rng.random())])

    def step(self, dt, ground_y_fn):
        alive = []
        g = 340.0
        for p in self.particles:
            p[4] += dt
            if p[4] >= p[5]:
                continue
            # Air drag + gravity
            p[2] *= (1.0 - 1.2 * dt)
            p[3] += g * dt
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            gy = ground_y_fn(p[0])
            if p[1] >= gy:
                p[1] = gy
                # Bounce with restitution + surface friction!
                p[3] = -abs(p[3]) * 0.42
                p[2] *= 0.68
            alive.append(p)
        self.particles = alive


class SteamPlumeSystem:
    """
    Physically simulated steam & smoke puffs with jet exhaust velocity,
    thermal buoyancy, air resistance, wind-field advection, and natural volumetric expansion.
    """
    def __init__(self, seed=515):
        self.rng = np.random.default_rng(seed)
        self.puffs = []  # [x, y, vx, vy, r0, r_grow, age, life, warm_t, seed_id]

    def emit(self, x, y, vx, vy, r0=6.0, r_grow=26.0, life=1.8, warm_t=0.0):
        jx = vx + self.rng.uniform(-12, 12)
        jy = vy + self.rng.uniform(-8, 8)
        sid = int(self.rng.integers(1, 9999))
        self.puffs.append([float(x), float(y), jx, jy, float(r0), float(r_grow), 0.0, float(life), float(warm_t), sid])

    def step(self, dt, wind_field=None, t=0.0, buoyancy=-28.0):
        alive = []
        for pf in self.puffs:
            pf[6] += dt
            if pf[6] >= pf[7]:
                continue
            wx, wy = wind_field.sample(pf[0], pf[1], t) if wind_field is not None else (0.0, 0.0)
            # Air drag smoothly blends puff velocity toward ambient wind + thermal buoyancy!
            drag = min(1.0, dt * 2.6)
            pf[2] += (wx - pf[2]) * drag
            pf[3] += (buoyancy + wy * 0.35 - pf[3]) * drag
            pf[0] += pf[2] * dt
            pf[1] += pf[3] * dt
            alive.append(pf)
        self.puffs = alive


class RainAndRippleSystem:
    """
    Individual ballistic rain droplets accelerating under gravity + wind slant.
    When droplets impact a rooftop, road, or puddle surface, they spawn real
    multi-frame pixel splash crowns and expanding concentric puddle ripples!
    """
    def __init__(self, w=480, h=270, count=140, seed=101):
        self.w = w
        self.h = h
        self.rng = np.random.default_rng(seed)
        self.drops = []   # [x, y, vx, vy, depth, impact_y]
        self.splashes = []  # [x, y, age, life]
        self.ripples = []   # [x, y, r, max_r, age, life]
        for _ in range(count):
            d = float(self.rng.random())
            x = float(self.rng.uniform(-30, w + 50))
            y = float(self.rng.uniform(-40, h))
            vy = 180.0 + d * 190.0
            vx = -32.0 - d * 36.0
            imp_y = float(self.rng.uniform(h * 0.58, h - 2))
            self.drops.append([x, y, vx, vy, d, imp_y])

    def add_ripple(self, x, y, max_r=22.0, life=0.65):
        self.ripples.append([float(x), float(y), 2.0, float(max_r), 0.0, float(life)])

    def add_splash(self, x, y, life=0.22):
        self.splashes.append([float(x), float(y), 0.0, float(life)])

    def step(self, dt, wind_field=None, t=0.0, puddle_rects=None):
        g = 240.0
        for dr in self.drops:
            d = dr[4]
            wx = -30.0 if wind_field is None else wind_field.sample(dr[0], dr[1], t)[0] * 0.7
            dr[2] += (wx - dr[2]) * min(1.0, dt * 3.0)
            dr[3] = min(420.0, dr[3] + g * dt * (0.4 + 0.6 * d))
            dr[0] += dr[2] * dt
            dr[1] += dr[3] * dt
            # Impact check!
            if dr[1] >= dr[5] or dr[1] >= self.h:
                ix, iy = dr[0], min(dr[5], self.h - 2)
                if 0 <= ix < self.w and d > 0.35:
                    self.add_splash(ix, iy, life=0.18)
                    if puddle_rects and self.rng.random() < 0.22:
                        for px0, py0, px1, py1 in puddle_rects:
                            if px0 <= ix <= px1 and py0 <= iy <= py1:
                                self.add_ripple(ix, iy, max_r=5.0 + d * 4.5, life=0.38)
                                break
                # Respawn droplet smoothly above top edge
                dr[0] = float(self.rng.uniform(-20, self.w + 65))
                dr[1] = float(self.rng.uniform(-32, -4))
                dr[3] = 180.0 + d * 180.0

        self.splashes = [s for s in self.splashes if (s.__setitem__(2, s[2] + dt) or True) and s[2] < s[3]]
        alive_r = []
        for rp in self.ripples:
            rp[4] += dt
            if rp[4] < rp[5]:
                frac = rp[4] / rp[5]
                rp[2] = 2.0 + (rp[3] - 2.0) * (1.0 - (1.0 - frac) ** 2)
                alive_r.append(rp)
        self.ripples = alive_r


class AerodynamicPetalSystem:
    """
    Physically simulated sakura cherry blossom petals:
      - Detach from real canopy branch coordinates under wind gusts
      - Fall under gravity balanced by aerodynamic drag + oscillating flutter lift
      - Tumble rotationally & settle naturally onto the ground path!
    """
    def __init__(self, seed=909):
        self.rng = np.random.default_rng(seed)
        self.petals = []  # [x, y, vx, vy, phase, size, col_idx, settled, age]

    def seed_airborne(self, count, x0, x1, y0, y1):
        for _ in range(count):
            self.petals.append([
                float(self.rng.uniform(x0, x1)),
                float(self.rng.uniform(y0, y1)),
                float(self.rng.uniform(-36, -12)),
                float(self.rng.uniform(8, 22)),
                float(self.rng.uniform(0, 6.28)),
                int(self.rng.choice([2, 2, 3, 3])),
                int(self.rng.integers(0, 4)),
                False,
                0.0,
            ])

    def detach_from_canopy(self, cx, cy, rx, ry, count=2):
        for _ in range(count):
            ang = self.rng.uniform(0, 6.28)
            rad = math.sqrt(self.rng.random())
            px = cx + math.cos(ang) * rx * rad
            py = cy + math.sin(ang) * ry * rad
            self.petals.append([
                px, py,
                float(self.rng.uniform(-18, -4)),
                float(self.rng.uniform(4, 14)),
                float(self.rng.uniform(0, 6.28)),
                int(self.rng.choice([2, 2, 3])),
                int(self.rng.integers(0, 4)),
                False,
                0.0,
            ])

    def step(self, dt, wind_field, t, ground_y=252.0, slow_scale=1.0):
        sdt = dt * slow_scale
        alive = []
        for p in self.petals:
            p[8] += sdt
            if p[7]:
                # Settled petal stays gently on path (can be nudged slightly by strong wind)
                if p[8] < 12.0:
                    alive.append(p)
                continue
            wx, wy = wind_field.sample(p[0], p[1], t)
            p[4] += sdt * 5.2
            # Aerodynamic flutter lift + gravity + air resistance
            flutter_x = math.sin(p[4]) * 16.0
            flutter_y = math.cos(p[4] * 1.4) * 14.0
            p[2] += ((wx * 1.15 + flutter_x) - p[2]) * min(1.0, sdt * 2.4)
            p[3] += ((24.0 + wy * 0.4 + flutter_y) - p[3]) * min(1.0, sdt * 2.8)
            p[0] += p[2] * sdt
            p[1] += p[3] * sdt
            if p[1] >= ground_y + (p[6] * 4):
                p[1] = ground_y + (p[6] * 4)
                p[2] *= 0.2
                p[3] = 0.0
                p[7] = True
            if -60 < p[0] < 680:
                alive.append(p)
        self.petals = alive


class BalloonPendulum:
    """Buoyant helium balloon tethered to a hand anchor via damped inverted pendulum physics."""
    def __init__(self, string_len=24.0):
        self.L = float(string_len)
        self.theta = 0.08  # angle from straight up (radians)
        self.omega = 0.0

    def step(self, dt, accel_x=0.0):
        # Buoyancy restoring torque + carriage horizontal acceleration inertia!
        g_buoy = 16.0
        damping = 1.6
        alpha = -(g_buoy / max(4.0, self.L)) * math.sin(self.theta) - (accel_x / max(4.0, self.L)) * math.cos(self.theta) - damping * self.omega
        self.omega += alpha * dt
        self.theta = max(-0.55, min(0.55, self.theta + self.omega * dt))

    def tip(self, hand_x, hand_y):
        bx = hand_x + math.sin(self.theta) * self.L
        by = hand_y - math.cos(self.theta) * self.L
        return bx, by
