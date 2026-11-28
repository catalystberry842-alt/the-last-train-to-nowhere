"""
audio_engine.py — Original Cinematic Soundtrack & Synchronized Foley Engine
Produces a mastered 70.0-second 44.1kHz 16-bit Stereo WAV soundtrack for
"THE LAST TRAIN TO NOWHERE" using physical/additive synthesis, formant choir,
bandpass foley design, and FFT stereo hall reverb.
"""

import math
import wave
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100
DURATION = 70.0
N_SAMPLES = int(SR * DURATION)


def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _bandpass(sig, lo, hi, order=3):
    sos = butter(order, [max(20.0, lo), min(SR * 0.48, hi)], btype='band', fs=SR, output='sos')
    return sosfilt(sos, sig)


def _lowpass(sig, cutoff, order=3):
    sos = butter(order, min(SR * 0.48, max(30.0, cutoff)), btype='low', fs=SR, output='sos')
    return sosfilt(sos, sig)


def _highpass(sig, cutoff, order=2):
    sos = butter(order, max(20.0, cutoff), btype='high', fs=SR, output='sos')
    return sosfilt(sos, sig)


def add_stereo(buf_l, buf_r, mono_or_stereo, t_sec, gain=1.0, pan=0.0):
    """Mix a mono or (L, R) audio clip into master stereo buffers at exact time t_sec."""
    idx = int(round(t_sec * SR))
    if idx >= N_SAMPLES:
        return
    if isinstance(mono_or_stereo, tuple):
        sl, sr = mono_or_stereo
        n = len(sl)
    else:
        n = len(mono_or_stereo)
        angle = (pan + 1.0) * math.pi * 0.25
        sl = mono_or_stereo * math.cos(angle)
        sr = mono_or_stereo * math.sin(angle)

    start_s = max(0, -idx)
    start_d = max(0, idx)
    end_d = min(N_SAMPLES, idx + n)
    length = end_d - start_d
    if length <= 0:
        return
    buf_l[start_d:end_d] += sl[start_s:start_s + length] * gain
    buf_r[start_d:end_d] += sr[start_s:start_s + length] * gain


# ==============================================================================
# INSTRUMENT SYNTHESIZERS
# ==============================================================================

def synth_felt_piano(midi_note, dur=2.8, vel=0.7):
    """Warm, nostalgic felt concert piano with hammer softness and subtle unison resonance."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    # Felt piano harmonic profile (warm fundamental, gentle upper partials, slight inharmonicity)
    harmonics = [(1, 1.00, 1.0), (2, 0.42, 1.55), (3, 0.16, 2.3), (4, 0.065, 3.2), (5, 0.024, 4.4)]
    sig = np.zeros(n, dtype=np.float64)
    # Decay rate scales naturally with pitch (bass sustains longer than treble)
    pitch_scale = max(0.55, min(2.2, (f0 / 261.63) ** 0.42))
    for k, amp, d_mult in harmonics:
        fk = f0 * k * (1.0 + 0.00018 * k * k)
        if fk > SR * 0.44:
            continue
        decay = np.exp(-t * (0.85 * pitch_scale * d_mult))
        # Subtle two-string unison detune for rich acoustic warmth
        w = 0.65 * np.sin(2.0 * np.pi * fk * t) + 0.35 * np.sin(2.0 * np.pi * (fk * 1.0011) * t + 0.4)
        sig += amp * decay * w

    # Soft felt hammer transient
    attack = 1.0 - np.exp(-t * 140.0)
    # Gentle tail fade-out to avoid clicks
    fade_n = min(n, int(SR * 0.12))
    env = attack
    env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    # Subtle low-frequency wooden key thump
    thump = np.sin(2.0 * np.pi * 95.0 * t) * np.exp(-t * 48.0) * 0.08
    out = (sig + thump) * env * vel
    return _lowpass(out, min(5200.0, f0 * 6.5 + 900.0), order=2)


def synth_string_pad(midi_notes, dur, vel=0.35, attack=0.9, release=1.2, bright=1800.0):
    """Lush wide stereo chamber string ensemble playing a chord with gentle vibrato."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    vib = np.sin(2.0 * np.pi * 5.1 * t) * 0.0032
    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)

    for idx, m in enumerate(midi_notes):
        f0 = midi_to_hz(m)
        # 4 detuned bowed string voices per chord tone
        detunes = [-0.0045, -0.0016, 0.0018, 0.0048]
        voice_l = np.zeros(n, dtype=np.float64)
        voice_r = np.zeros(n, dtype=np.float64)
        for di, dt in enumerate(detunes):
            phase = 2.0 * np.pi * f0 * (1.0 + dt) * (t + np.cumsum(vib) / SR)
            # Warm band-limited bowed saw-triangle blend (first 7 harmonics)
            s = np.zeros(n, dtype=np.float64)
            for k in range(1, 8):
                if f0 * k < SR * 0.42:
                    s += (1.0 / (k ** 1.18)) * np.sin(phase * k + di * 0.9)
            if di % 2 == 0:
                voice_l += s * 0.35
                voice_r += s * 0.18
            else:
                voice_l += s * 0.18
                voice_r += s * 0.35
        out_l += voice_l
        out_r += voice_r

    # Smooth expressive swell envelope
    env = np.ones(n, dtype=np.float64)
    na = min(n // 2, int(SR * attack))
    nr = min(n // 2, int(SR * release))
    if na > 0:
        env[:na] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, na))
    if nr > 0:
        env[-nr:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, nr))

    norm = max(1.0, len(midi_notes) * 0.65)
    out_l = _lowpass(out_l, bright, order=2) * env * (vel / norm)
    out_r = _lowpass(out_r, bright, order=2) * env * (vel / norm)
    return out_l, out_r


def synth_choir_pad(midi_notes, dur, vel=0.28, attack=1.4, release=1.8):
    """Soft ethereal vocal choir pad using dual vowel formant bandpass filtering ("Ooh/Aah")."""
    sl, sr = synth_string_pad(midi_notes, dur, vel=1.0, attack=attack, release=release, bright=3200.0)
    # Blend warm 'Ooh' (380Hz, 850Hz) and tender 'Aah' (680Hz, 1180Hz) vocal formants
    fl = (_bandpass(sl, 280, 520, 2) * 0.8 + _bandpass(sl, 620, 1280, 2) * 0.55)
    fr = (_bandpass(sr, 280, 520, 2) * 0.8 + _bandpass(sr, 620, 1280, 2) * 0.55)
    return fl * vel, fr * vel


def synth_celesta(midi_note, dur=1.8, vel=0.35):
    """Crystalline nostalgic music-box/celesta bell shimmer for magical ticket & cosmic memories."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)
    sig = (np.sin(2 * np.pi * f0 * t) * np.exp(-t * 2.2)
           + 0.35 * np.sin(2 * np.pi * f0 * 2.0 * t) * np.exp(-t * 3.8)
           + 0.14 * np.sin(2 * np.pi * f0 * 4.02 * t) * np.exp(-t * 6.5))
    env = 1.0 - np.exp(-t * 280.0)
    return sig * env * vel


def synth_train_horn(dur=3.8, distant=True, pitch_shift=1.0):
    """Melancholic vintage 3-chime railroad horn (D4-F4-A4 minor chord) with foggy valley resonance."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    freqs = [293.66 * pitch_shift, 349.23 * pitch_shift, 440.0 * pitch_shift]
    # Gentle pitch settle on attack & slight droop on release (classic air-horn realism!)
    pitch_env = 1.0 - 0.014 * np.exp(-t * 6.0) - 0.012 * np.clip((t - (dur - 0.9)) / 0.9, 0.0, 1.0)
    sig = np.zeros(n, dtype=np.float64)
    for fi, f in enumerate(freqs):
        ph = 2.0 * np.pi * np.cumsum(f * pitch_env) / SR
        w = (np.sin(ph) + 0.48 * np.sin(2 * ph) + 0.28 * np.sin(3 * ph)
             + 0.14 * np.sin(4 * ph) + 0.06 * np.sin(5 * ph))
        sig += w * [1.0, 0.85, 0.72][fi]

    # Soft brass saturation + breathy air noise
    rng = np.random.default_rng(77)
    air = _bandpass(rng.standard_normal(n), 600, 2200, 2) * 0.06
    sig = np.tanh((sig * 0.35 + air) * 1.4)

    # Smooth air-valve envelope
    env = np.ones(n, dtype=np.float64)
    na = int(SR * 0.28)
    nr = int(SR * 1.1)
    env[:na] = np.linspace(0.0, 1.0, na) ** 1.4
    env[-nr:] *= np.linspace(1.0, 0.0, nr) ** 1.6
    sig *= env

    cutoff = 920.0 if distant else 1850.0
    sig = _lowpass(sig, cutoff, order=3)
    # Add foggy valley slapback echo!
    d1 = int(SR * 0.42)
    d2 = int(SR * 0.88)
    out = sig.copy()
    if d1 < n:
        out[d1:] += sig[:-d1] * 0.36
    if d2 < n:
        out[d2:] += sig[:-d2] * 0.16
    return out


# ==============================================================================
# ENVIRONMENTAL FOLEY & SOUND EFFECTS
# ==============================================================================

def synth_rain_bed(dur, seed=11):
    """Stereo midnight rain texture with soft distant city rumble."""
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    wl = rng.standard_normal(n)
    wr = rng.standard_normal(n)
    # Layered steady rainfall (mid-high patter + soft low rumble)
    rain_l = _bandpass(wl, 900, 6200, 2) * 0.075 + _lowpass(wl, 220, 2) * 0.045
    rain_r = _bandpass(wr, 900, 6200, 2) * 0.075 + _lowpass(wr, 220, 2) * 0.045
    return rain_l, rain_r


def synth_footstep_splash(seed=1):
    """Crisp wet puddle boot footstep splash."""
    rng = np.random.default_rng(seed)
    n = int(SR * 0.18)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    thud = np.sin(2 * np.pi * 115 * t) * np.exp(-t * 36) * 0.32
    splash = _bandpass(noise, 1400, 5600, 2) * np.exp(-t * 22) * 0.28
    return thud + splash


def synth_clock_chime(midi_note=76, dur=2.6):
    """Distant resonant midnight clocktower bell chime."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    f0 = midi_to_hz(midi_note)
    sig = (np.sin(2 * np.pi * f0 * t) * np.exp(-t * 1.1)
           + 0.45 * np.sin(2 * np.pi * f0 * 2.0 * t) * np.exp(-t * 1.7)
           + 0.25 * np.sin(2 * np.pi * f0 * 2.4 * t) * np.exp(-t * 2.4)
           + 0.15 * np.sin(2 * np.pi * f0 * 3.0 * t) * np.exp(-t * 3.2))
    return _lowpass(sig, 2200, 2) * 0.28


def synth_split_flap_clatter(dur=0.65):
    """Mechanical vintage railway departure board split-flap clatter!"""
    rng = np.random.default_rng(404)
    n = int(SR * dur)
    sig = np.zeros(n)
    for ci in range(11):
        pos = int((ci * 0.052 + rng.uniform(0, 0.012)) * SR)
        clen = int(SR * 0.025)
        if pos + clen < n:
            t = np.arange(clen) / SR
            click = _bandpass(rng.standard_normal(clen), 1200, 4800, 2) * np.exp(-t * 160) * 0.55
            sig[pos:pos + clen] += click
    return sig


def synth_train_arrival_sfx(dur=7.0):
    """Heavy mechanical locomotive rumble, rhythmic chugs, steel brake screech, steam hiss & sliding doors."""
    rng = np.random.default_rng(505)
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)

    # 1. Heavy locomotive low iron rumble swelling as train approaches (0.0 -> 4.3s), then idling
    rumble_env = np.clip(t / 3.2, 0.15, 1.0) * np.where(t < 4.35, 1.0, np.exp(-(t - 4.35) * 1.1) * 0.65 + 0.18)
    # Slowing chug pulse as brakes lock
    chug_freq = np.clip(5.2 - t * 0.95, 0.5, 5.2)
    chug_mod = 0.65 + 0.35 * np.sin(2 * np.pi * np.cumsum(chug_freq) / SR)
    rumble = _lowpass(noise, 135, 3) * rumble_env * chug_mod * 0.85

    # 2. High metallic steel wheel brake screech & spark sizzle (1.8s -> 4.35s)
    brake_mask = np.clip((t - 1.7) / 0.5, 0, 1) * np.clip((4.4 - t) / 0.35, 0, 1)
    screech = (np.sin(2 * np.pi * 2480 * t + np.sin(2 * np.pi * 17 * t) * 4.0) * 0.12
               + np.sin(2 * np.pi * 3190 * t) * 0.08
               + _bandpass(noise, 2600, 6800, 2) * 0.35) * brake_mask * 0.22

    # 3. Deep cinematic sub-bass impact right when the massive iron train halts (t = 4.33s)!
    hit_t = np.maximum(0.0, t - 4.33)
    hit = np.where(t >= 4.33, np.sin(2 * np.pi * (62 * np.exp(-hit_t * 2.2) + 34) * hit_t) * np.exp(-hit_t * 2.8) * 0.55, 0.0)

    # 4. Pressurized steam burst release (t = 4.1s -> 6.4s)
    steam_env = np.where(t >= 4.05, (1.0 - np.exp(-(t - 4.05) * 12)) * np.exp(-(t - 4.05) * 1.15), 0.0)
    steam = _bandpass(noise, 1100, 5200, 2) * steam_env * 0.30

    # 5. Pneumatic brass double doors sliding open smoothly (t = 4.75s -> 5.9s)
    door_env = np.clip((t - 4.75) / 0.12, 0, 1) * np.clip((5.95 - t) / 0.25, 0, 1)
    door = (_bandpass(noise, 450, 1800, 2) * 0.18 + np.sin(2 * np.pi * 185 * t) * 0.05) * door_env

    total = rumble + screech + hit + steam + door
    return total * 0.72, total * 0.72


def synth_rail_clack_loop(dur=8.0):
    """Gentle nostalgic rhythmic train-on-rails clickety-clack accelerating smoothly into cosmic flight!"""
    rng = np.random.default_rng(707)
    n = int(SR * dur)
    sig = np.zeros(n)
    t_cur = 0.25
    step = 0
    while t_cur < dur - 0.3:
        # Pair of rail joint clacks (da-dum ... da-dum)
        for sub_dt, g in [(0.0, 0.25), (0.14, 0.19)]:
            idx = int((t_cur + sub_dt) * SR)
            clen = int(SR * 0.045)
            if idx + clen < n:
                tt = np.arange(clen) / SR
                clack = (_lowpass(rng.standard_normal(clen), 420, 2) * 0.5 + np.sin(2 * np.pi * 145 * tt) * 0.3) * np.exp(-tt * 75)
                sig[idx:idx + clen] += clack * g
        # Accelerates smoothly then fades into ethereal flight
        t_cur += max(0.36, 0.72 - step * 0.035)
        step += 1
    # Fade out gently once train glides over the cosmic ocean (after 3.5s)
    t = np.arange(n) / SR
    fade = np.clip(1.0 - (t - 3.0) / 2.2, 0.0, 1.0)
    return sig * fade


def apply_stereo_hall_reverb(buf_l, buf_r, wet=0.30):
    """Synthesize a rich, lush concert-hall stereo impulse response & convolve via FFT."""
    rng = np.random.default_rng(999)
    ir_len = int(SR * 2.1)
    t = np.arange(ir_len) / SR
    decay = np.exp(-t * 2.4)
    ir_l = _lowpass(rng.standard_normal(ir_len) * decay, 4600, 2)
    ir_r = _lowpass(rng.standard_normal(ir_len) * decay, 4400, 2)
    # Subtle pre-delay for spacious cinema clarity
    pre = int(SR * 0.022)
    ir_l[:pre] = 0.0
    ir_r[:pre] = 0.0
    ir_l /= (np.sqrt(np.sum(ir_l ** 2)) + 1e-9)
    ir_r /= (np.sqrt(np.sum(ir_r ** 2)) + 1e-9)

    wet_l = fftconvolve(buf_l, ir_l, mode='full')[:N_SAMPLES]
    wet_r = fftconvolve(buf_r, ir_r, mode='full')[:N_SAMPLES]
    return buf_l * (1.0 - wet * 0.35) + wet_l * wet, buf_r * (1.0 - wet * 0.35) + wet_r * wet


# ==============================================================================
# COMPLETE 70-SECOND CINEMATIC COMPOSITION & FOLEY ASSEMBLY
# ==============================================================================

def build_soundtrack(out_wav_path):
    music_l = np.zeros(N_SAMPLES, dtype=np.float64)
    music_r = np.zeros(N_SAMPLES, dtype=np.float64)
    sfx_l = np.zeros(N_SAMPLES, dtype=np.float64)
    sfx_r = np.zeros(N_SAMPLES, dtype=np.float64)

    # Helper to add piano notes cleanly
    def piano(t_sec, midi, dur=2.6, vel=0.45, pan=0.0):
        add_stereo(music_l, music_r, synth_felt_piano(midi, dur=dur, vel=vel), t_sec, gain=1.0, pan=pan)

    # ------------------------------------------------------------------
    # SHOT 1 (0:00 – 0:07): THE FORGOTTEN CITY
    # Rain, distant train horn, sparse haunting felt piano, midnight chime
    # ------------------------------------------------------------------
    rl, rr = synth_rain_bed(34.5, seed=101)
    # Rain volume envelope across Shots 1-5:
    # Full outdoors Shot 1 (0-7), muffled quiet indoors Shot 2 (7-13),
    # crisp outdoors Shot 3 (13-20), echoing station Shot 4-5 (20-34), fade out entering train (34)
    t_rain = np.arange(len(rl)) / SR
    rain_env = np.ones_like(t_rain)
    rain_env *= np.clip(t_rain / 0.8, 0, 1)  # smooth fade in
    # Dip softly indoors during Shot 2 (7.0-13.0)
    indoor = (t_rain >= 7.0) & (t_rain < 13.0)
    rain_env[indoor] = 0.28
    # Gentle smooth transitions at boundaries
    rain_env *= np.clip((34.3 - t_rain) / 0.7, 0, 1)
    add_stereo(sfx_l, sfx_r, (rl * rain_env, rr * rain_env), 0.0, gain=0.95)

    # Distant train horn echoing from blackness at 0:00.35!
    add_stereo(sfx_l, sfx_r, synth_train_horn(dur=3.8, distant=True, pitch_shift=0.92), 0.35, gain=0.34, pan=-0.25)

    # Haunting sparse opening felt piano in D minor (0:01.6 – 0:06.8)
    s1_notes = [
        (1.6, 50, 3.2, 0.34, -0.15), (1.6, 62, 2.8, 0.32, 0.10),
        (2.7, 69, 2.6, 0.34, 0.18),  (3.6, 65, 2.4, 0.30, 0.05),
        (4.5, 67, 2.6, 0.32, -0.05), (5.5, 64, 2.8, 0.36, 0.12),
    ]
    for tn, mn, dn, vn, pn in s1_notes:
        piano(tn, mn, dn, vn, pn)

    # Midnight clocktower chimes right at 0:04.9 (12:00!)
    add_stereo(sfx_l, sfx_r, synth_clock_chime(74, 2.4), 4.92, gain=0.32, pan=0.18)
    add_stereo(sfx_l, sfx_r, synth_clock_chime(69, 2.6), 5.62, gain=0.28, pan=0.18)

    # ------------------------------------------------------------------
    # SHOT 2 (0:07 – 0:13): THE TICKET
    # Intimate delicate piano + magical celesta shimmer on "Come home."
    # ------------------------------------------------------------------
    add_stereo(music_l, music_r, synth_string_pad([50, 57, 62], 6.2, vel=0.14, attack=1.2, release=1.4, bright=1100), 7.0)
    s2_notes = [
        (7.4, 62, 2.4, 0.36, -0.1),  (8.2, 65, 2.2, 0.34, 0.05),
        (9.0, 69, 2.6, 0.38, 0.15),  (9.9, 67, 2.2, 0.32, 0.0),
        (10.8, 70, 2.4, 0.38, 0.12), (11.6, 69, 2.8, 0.42, 0.18),
    ]
    for tn, mn, dn, vn, pn in s2_notes:
        piano(tn, mn, dn, vn, pn)
    # Magical crystalline celesta shimmer as "Come home." appears (0:11.2)!
    for ci, (ct, cm) in enumerate([(11.15, 81), (11.45, 84), (11.78, 86), (12.15, 89)]):
        add_stereo(music_l, music_r, synth_celesta(cm, dur=2.0, vel=0.22), ct, pan=-0.2 + ci * 0.15)

    # ------------------------------------------------------------------
    # SHOT 3 (0:13 – 0:20): THE JOURNEY
    # Gentle warm electronic/string pulse, piano melody, rhythmic wet footsteps!
    # ------------------------------------------------------------------
    add_stereo(music_l, music_r, synth_string_pad([46, 53, 58, 62], 3.8, vel=0.20, attack=0.8, release=1.0, bright=1400), 13.0)
    add_stereo(music_l, music_r, synth_string_pad([48, 55, 60, 64], 3.8, vel=0.22, attack=0.8, release=1.2, bright=1550), 16.5)
    s3_notes = [
        (13.2, 58, 2.2, 0.34, -0.15), (13.8, 65, 2.0, 0.36, 0.1),
        (14.6, 69, 2.2, 0.38, 0.18),  (15.4, 67, 2.0, 0.34, 0.05),
        (16.2, 65, 2.4, 0.36, -0.05), (17.0, 64, 2.2, 0.34, 0.10),
        (17.8, 67, 2.2, 0.38, 0.15),  (18.8, 69, 2.6, 0.40, 0.20),
    ]
    for tn, mn, dn, vn, pn in s3_notes:
        piano(tn, mn, dn, vn, pn)
    # Synchronized wet puddle boot footsteps during Ren's walk (0:13.3 – 0:19.8)
    for fi in range(11):
        ft = 13.35 + fi * 0.58
        add_stereo(sfx_l, sfx_r, synth_footstep_splash(seed=300 + fi), ft, gain=0.28, pan=(-0.12 if fi % 2 == 0 else 0.12))

    # ------------------------------------------------------------------
    # SHOT 4 (0:20 – 0:27): THE STATION
    # Mysterious cavernous tension, split-flap NOWHERE board, closer train horn!
    # ------------------------------------------------------------------
    add_stereo(music_l, music_r, synth_string_pad([38, 50, 57, 65], 7.2, vel=0.24, attack=1.2, release=1.4, bright=1150), 20.0)
    piano(20.6, 50, 3.0, 0.38, -0.2)
    piano(21.4, 62, 2.8, 0.34, 0.1)
    piano(23.2, 65, 2.8, 0.36, 0.15)
    piano(25.0, 64, 3.0, 0.38, 0.0)
    # Mechanical split-flap board clatter right as NOWHERE flips in (0:22.2)!
    add_stereo(sfx_l, sfx_r, synth_split_flap_clatter(0.62), 22.18, gain=0.44, pan=0.0)
    # Closer resonant train horn echoing down the tunnel right as headlights appear (0:24.2)!
    add_stereo(sfx_l, sfx_r, synth_train_horn(dur=3.4, distant=False, pitch_shift=0.98), 24.15, gain=0.38, pan=0.32)

    # ------------------------------------------------------------------
    # SHOT 5 (0:27 – 0:34): THE ARRIVAL
    # Heavy locomotive rumble, brake screech, percussion hit, steam & golden door chord!
    # ------------------------------------------------------------------
    add_stereo(sfx_l, sfx_r, synth_train_arrival_sfx(7.0), 27.0, gain=0.90)
    add_stereo(music_l, music_r, synth_string_pad([38, 45, 50, 57], 4.6, vel=0.28, attack=0.9, release=1.2, bright=1500), 27.0)
    # Warm golden major chord blooms right when the brass doors slide open (0:31.8)!
    add_stereo(music_l, music_r, synth_string_pad([41, 53, 57, 60, 65], 3.5, vel=0.26, attack=0.6, release=1.2, bright=2100), 31.6)
    piano(31.8, 65, 2.8, 0.44, -0.1)
    piano(32.4, 69, 2.8, 0.42, 0.1)
    piano(33.0, 72, 2.8, 0.45, 0.2)

    # ------------------------------------------------------------------
    # SHOT 6 (0:34 – 0:41): THE PASSENGERS
    # Intimate nostalgic piano & warm chamber strings; tender hush when girl smiles!
    # ------------------------------------------------------------------
    add_stereo(music_l, music_r, synth_string_pad([46, 53, 58, 62], 3.8, vel=0.24, attack=0.9, release=1.1, bright=1700), 34.0)
    add_stereo(music_l, music_r, synth_string_pad([41, 53, 57, 60], 3.8, vel=0.26, attack=0.9, release=1.2, bright=1850), 37.5)
    s6_notes = [
        (34.3, 69, 2.4, 0.40, 0.12), (35.1, 65, 2.2, 0.36, 0.0),
        (35.9, 67, 2.2, 0.38, -0.05),(36.7, 62, 2.6, 0.36, -0.12),
        (37.7, 65, 2.4, 0.40, 0.05), (38.5, 69, 2.8, 0.44, 0.18),  # Girl turns & smiles!
        (39.6, 72, 2.8, 0.42, 0.22),
    ]
    for tn, mn, dn, vn, pn in s6_notes:
        piano(tn, mn, dn, vn, pn)
    # Soft single celesta sparkle right when the little girl smiles (0:38.6)!
    add_stereo(music_l, music_r, synth_celesta(84, dur=2.2, vel=0.20), 38.6, pan=0.18)

    # ------------------------------------------------------------------
    # SHOT 7 (0:41 – 0:49): THE REVELATION
    # Accelerating rail clacks morphing into sweeping cosmic orchestral build!
    # ------------------------------------------------------------------
    add_stereo(sfx_l, sfx_r, synth_rail_clack_loop(8.0), 41.0, gain=0.45)
    # Sweeping ascending orchestral chords (BbMaj7 -> Csus4 -> Dm9 -> F/C)
    add_stereo(music_l, music_r, synth_string_pad([46, 53, 58, 62, 69], 4.2, vel=0.30, attack=1.0, release=1.0, bright=2100), 41.0)
    add_stereo(music_l, music_r, synth_string_pad([48, 55, 60, 64, 72], 4.4, vel=0.36, attack=0.9, release=1.2, bright=2600), 44.6)
    # Flowing emotional piano arpeggios + cosmic memory celesta sparkles!
    s7_arp = [
        (41.2, 58), (41.65, 62), (42.1, 65), (42.55, 69),
        (43.0, 74), (43.5, 72),  (44.0, 69), (44.5, 72),
        (45.0, 74), (45.5, 76),  (46.0, 77), (46.6, 79),
        (47.2, 81), (47.9, 79),  (48.5, 77),
    ]
    for idx_a, (ta, ma) in enumerate(s7_arp):
        piano(ta, ma, dur=2.6, vel=0.40 + 0.008 * idx_a, pan=-0.2 + (idx_a % 5) * 0.1)
        if ta >= 44.5 and idx_a % 2 == 0:
            add_stereo(music_l, music_r, synth_celesta(ma + 12, dur=1.8, vel=0.16), ta + 0.08, pan=0.25 if idx_a % 4 == 0 else -0.25)

    # ------------------------------------------------------------------
    # SHOT 8 (0:49 – 0:57): THE FINAL DESTINATION
    # Golden sunset arrival! Warm strings, gentle breeze, hopeful rising piano!
    # ------------------------------------------------------------------
    # Soft countryside sunset breeze
    rng_b = np.random.default_rng(808)
    breeze_n = int(SR * 16.0)
    bt = np.arange(breeze_n) / SR
    breeze = _bandpass(rng_b.standard_normal(breeze_n), 280, 1100, 2) * (0.025 + 0.015 * np.sin(bt * 0.7))
    breeze *= np.clip(bt / 1.0, 0, 1) * np.clip((16.0 - bt) / 1.0, 0, 1)
    add_stereo(sfx_l, sfx_r, (breeze, np.roll(breeze, 800)), 49.0, gain=0.95)

    # Warm glowing sunset harmony (FMaj7 -> Gm7 -> C9 -> FMaj9)
    add_stereo(music_l, music_r, synth_string_pad([41, 53, 57, 60, 64], 4.4, vel=0.34, attack=1.0, release=1.2, bright=2400), 49.0)
    add_stereo(music_l, music_r, synth_string_pad([43, 55, 58, 62, 67], 4.4, vel=0.38, attack=0.9, release=1.2, bright=2700), 53.0)
    s8_notes = [
        (49.4, 65, 2.6, 0.42, -0.1), (50.2, 69, 2.4, 0.42, 0.05),
        (51.0, 72, 2.6, 0.46, 0.15), (52.0, 74, 2.6, 0.44, 0.10),
        (53.2, 72, 2.4, 0.46, 0.0),  (54.0, 74, 2.6, 0.48, 0.12),  # Grandfather raises hand!
        (54.9, 76, 2.6, 0.50, 0.18), (55.8, 77, 3.0, 0.52, 0.22),
    ]
    for tn, mn, dn, vn, pn in s8_notes:
        piano(tn, mn, dn, vn, pn)

    # ------------------------------------------------------------------
    # SHOT 9 (0:57 – 1:05): THE REUNION — FULL ORCHESTRAL & CHOIR CLIMAX!
    # Soaring emotional resolution (FMaj9 -> BbMaj7 -> C/F -> Radiant FMaj9!)
    # ------------------------------------------------------------------
    add_stereo(music_l, music_r, synth_string_pad([41, 48, 53, 57, 60, 69], 4.5, vel=0.46, attack=0.8, release=1.4, bright=3200), 57.0)
    add_stereo(music_l, music_r, synth_choir_pad([53, 57, 60, 65, 69], 4.8, vel=0.36, attack=1.1, release=1.6), 57.2)

    # Peak emotional swell RIGHT as Ren leaps into Grandfather's embrace (0:59.6)!
    add_stereo(music_l, music_r, synth_string_pad([34, 46, 53, 58, 62, 69, 74], 5.6, vel=0.50, attack=0.9, release=2.2, bright=3400), 59.5)
    add_stereo(music_l, music_r, synth_choir_pad([58, 62, 65, 69, 72], 5.4, vel=0.40, attack=1.0, release=2.2), 59.6)

    # Heartfelt soaring piano theme during reunion + gentle hushed resolution during stillness!
    s9_notes = [
        (57.2, 77, 2.8, 0.50, 0.10), (58.0, 76, 2.4, 0.48, 0.05),
        (58.8, 72, 2.6, 0.48, -0.05),(59.6, 77, 3.8, 0.56, 0.15),  # THE EMBRACE!
        (59.6, 53, 4.0, 0.44, -0.20),(60.8, 81, 3.2, 0.52, 0.20),
        (61.8, 79, 3.0, 0.46, 0.12), (62.8, 77, 3.2, 0.42, 0.05),
        (63.8, 76, 2.6, 0.34, 0.0),  # Decrescendo into golden stillness!
    ]
    for tn, mn, dn, vn, pn in s9_notes:
        piano(tn, mn, dn, vn, pn)

    # ------------------------------------------------------------------
    # SHOT 10 (1:05 – 1:10): THE LAST TRAIN
    # Hushed emptiness, one final resonant piano note, faint distant horn, silence.
    # ------------------------------------------------------------------
    # Soft fade of lingering warmth as empty carriage & fading ticket appear (1:05.0–1:07.2)
    add_stereo(music_l, music_r, synth_string_pad([50, 57, 62], 2.2, vel=0.14, attack=0.3, release=1.4, bright=900), 65.0)
    add_stereo(music_l, music_r, synth_celesta(86, dur=1.9, vel=0.14), 65.8, pan=0.0)

    # ONE FINAL SOLITARY PIANO NOTE right as "THE LAST TRAIN TO NOWHERE" appears (1:07.4)!
    piano(67.42, 74, dur=2.5, vel=0.44, pan=0.0)
    piano(67.42, 50, dur=2.5, vel=0.30, pan=-0.05)

    # ONE VERY FAINT DISTANT TRAIN HORN echoing far away (1:07.9), fading into pure silence!
    add_stereo(sfx_l, sfx_r, synth_train_horn(dur=2.1, distant=True, pitch_shift=0.92), 67.85, gain=0.16, pan=-0.30)

    # ------------------------------------------------------------------
    # MASTERING: LUSH STEREO HALL REVERB + CLEAN MIX + SOFT LIMITER
    # ------------------------------------------------------------------
    music_l, music_r = apply_stereo_hall_reverb(music_l, music_r, wet=0.34)
    # Subtle room glue on SFX
    sfx_l, sfx_r = apply_stereo_hall_reverb(sfx_l, sfx_r, wet=0.14)

    master_l = music_l + sfx_l
    master_r = music_r + sfx_r

    # Clean fade-out in final 0.5s into pure silence
    tail_n = int(SR * 0.55)
    master_l[-tail_n:] *= np.linspace(1.0, 0.0, tail_n) ** 1.5
    master_r[-tail_n:] *= np.linspace(1.0, 0.0, tail_n) ** 1.5

    # Gentle cinematic soft-clipper & peak normalization to -1.0 dBFS
    peak = max(np.max(np.abs(master_l)), np.max(np.abs(master_r)), 1e-6)
    scale = 0.88 / peak
    master_l = np.tanh(master_l * scale * 1.15) / np.tanh(1.15) * 0.90
    master_r = np.tanh(master_r * scale * 1.15) / np.tanh(1.15) * 0.90

    # Write 16-bit Stereo WAV
    pcm = np.empty((N_SAMPLES, 2), dtype=np.int16)
    pcm[:, 0] = np.clip(master_l * 32767.0, -32767, 32767).astype(np.int16)
    pcm[:, 1] = np.clip(master_r * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(out_wav_path, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    print(f"Soundtrack mastered: {out_wav_path} ({DURATION:.1f}s stereo 44.1kHz, peak={peak:.3f})")


if __name__ == '__main__':
    build_soundtrack('/home/antigravity/the-last-train-to-nowhere/soundtrack.wav')
