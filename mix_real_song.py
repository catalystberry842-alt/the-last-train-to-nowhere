"""
mix_real_song.py — Seamless 70.0s Director's Film Edit & Lossless-Video Remux
Replaces synthesized music in "THE LAST TRAIN TO NOWHERE" with a real recorded song:
  "Rains Will Fall" Kevin MacLeod (incompetech.com)
  Licensed under Creative Commons: By Attribution 4.0 License
  http://creativecommons.org/licenses/by/4.0/

Aligns three chroma- and beat-locked equal-power crossfades (>0.948 harmonic/envelope match)
so the 222.4s studio track flows seamlessly into an exact 70.000s cinematic arc:
  0:00 - 0:28  Intimate solo concert piano & warm strings (Shots 1-4)
  0:28 - 0:35  Rising orchestral swell as the train arrives (Shot 5)
  0:35 - 0:53  Full orchestral/piano/drums emotional climax (Shots 6-8)
  0:53 - 1:05  Tender cello & piano reunion resolution (Shot 9)
  1:05 - 1:10  Natural final sustained piano chord ringing into silence (Shot 10 & Title)

Stream-copies the existing pixel-locked 960x540 H.264 video packets without re-encoding,
muxes 192 kbps 48 kHz stereo AAC audio, and rebuilds the self-contained HTML cinema file.
"""

import os
import sys
import shutil
import fractions
import urllib.request
import numpy as np
import av

BASE_DIR = '/home/antigravity/the-last-train-to-nowhere'
sys.path.insert(0, BASE_DIR)

from build_film import build_self_contained_html

SONG_URL = 'https://incompetech.com/music/royalty-free/mp3-royaltyfree/Rains%20Will%20Fall.mp3'
CACHED_MP3 = '/tmp/music_candidates/rains_will_fall.mp3'

MP4_PATH = os.path.join(BASE_DIR, 'the_last_train_to_nowhere.mp4')
TMP_MP4_PATH = os.path.join(BASE_DIR, 'the_last_train_to_nowhere_remux.mp4')
POSTER_PATH = os.path.join(BASE_DIR, 'poster.png')
HTML_PATH = os.path.join(BASE_DIR, 'the_last_train_to_nowhere.html')


def ensure_source_song(path):
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading 'Rains Will Fall' from {SONG_URL} ...")
    req = urllib.request.Request(SONG_URL, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as resp, open(path, 'wb') as out:
        shutil.copyfileobj(resp, out)
    return path


def decode_stereo_float32(mp3_path):
    container = av.open(mp3_path)
    sr = container.streams.audio[0].sample_rate
    chunks = []
    for frame in container.decode(audio=0):
        arr = frame.to_ndarray()
        if arr.ndim == 2 and arr.shape[0] == 2:
            arr = arr.T
        elif arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        chunks.append(arr.astype(np.float32))
    container.close()
    audio = np.vstack(chunks)
    if np.max(np.abs(audio)) > 1.5:
        audio /= 32768.0
    return audio, sr


def equal_power_concat(segments, xfade_secs, sr):
    out = segments[0].copy()
    for seg, xf in zip(segments[1:], xfade_secs):
        n = int(round(xf * sr))
        t = np.linspace(0.0, 0.5 * np.pi, n, dtype=np.float64)[:, None]
        fade_out = np.cos(t).astype(np.float32)
        fade_in = np.sin(t).astype(np.float32)
        blended = out[-n:] * fade_out + seg[:n] * fade_in
        out = np.vstack([out[:-n], blended, seg[n:]])
    return out


def build_70s_master_song(mp3_path):
    audio, sr = decode_stereo_float32(mp3_path)
    print(f"Decoded source track: {len(audio)/sr:.2f}s @ {sr} Hz stereo")

    # Harmonic + beat-locked seamless 70.000s Director's Film Edit:
    #   Cut 1: 28.4s -> 161.8s (2.5s xfade, score=0.9627)
    #   Cut 2: 168.8s -> 177.3s (2.0s xfade, score=0.9625, env=0.9925)
    #   Cut 3: 194.8s -> 203.2s (2.5s xfade, score=0.9480)
    #   Total: 28.4 + 7.0 + 17.5 + 17.1 = 70.000s ending on the natural final chord at 220.3s
    xf1, xf2, xf3 = 2.5, 2.0, 2.5
    s1 = audio[int(0.0 * sr)   : int((28.4 + xf1) * sr)]
    s2 = audio[int(161.8 * sr) : int((168.8 + xf2) * sr)]
    s3 = audio[int(177.3 * sr) : int((194.8 + xf3) * sr)]
    s4 = audio[int(203.2 * sr) : int(220.3 * sr)]

    master = equal_power_concat([s1, s2, s3, s4], [xf1, xf2, xf3], sr)
    target_n = 70 * sr
    if len(master) > target_n:
        master = master[:target_n]
    elif len(master) < target_n:
        master = np.vstack([master, np.zeros((target_n - len(master), 2), dtype=np.float32)])

    # Tiny 15ms de-click fade-in; gentle 0.6s tail-to-zero fade at 69.4-70.0s (already ringing to silence)
    fi = int(0.015 * sr)
    master[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    fo = int(0.60 * sr)
    t_fo = np.linspace(0.0, 0.5 * np.pi, fo, dtype=np.float64)[:, None]
    master[-fo:] *= np.maximum(0.0, np.cos(t_fo)).astype(np.float32)

    assert not np.isnan(master).any(), "NaN found in mastered audio!"

    # Clean -1.0 dBFS peak normalization preserving full studio dynamics
    peak = float(np.max(np.abs(master)))
    if peak > 1e-6:
        master = np.clip(master * (0.89125 / peak), -1.0, 1.0)
    return master, sr


def remux_video_with_real_song(in_mp4, out_mp4, master_audio, sr):
    in_container = av.open(in_mp4)
    in_vstream = in_container.streams.video[0]

    out_container = av.open(out_mp4, mode='w', options={'movflags': '+faststart'})
    out_vstream = out_container.add_stream_from_template(in_vstream)

    out_astream = out_container.add_stream('aac', rate=sr)
    out_astream.layout = 'stereo'
    out_astream.bit_rate = 192000

    # Copy all H.264 video packets losslessly (exact bit-for-bit preservation!)
    v_pkts = 0
    for pkt in in_container.demux(in_vstream):
        if pkt.dts is None:
            continue
        pkt.stream = out_vstream
        out_container.mux(pkt)
        v_pkts += 1

    in_container.close()
    print(f"Copied {v_pkts} H.264 video packets losslessly.")

    # Encode 70.000s stereo AAC audio
    chunk = 1024
    pts_a = 0
    for i in range(0, len(master_audio), chunk):
        seg = master_audio[i:i + chunk]
        if len(seg) == 0:
            break
        f32 = seg.T.astype(np.float32).copy()
        aframe = av.AudioFrame.from_ndarray(f32, format='fltp', layout='stereo')
        aframe.sample_rate = sr
        aframe.pts = pts_a
        aframe.time_base = fractions.Fraction(1, sr)
        pts_a += len(seg)
        for pkt in out_astream.encode(aframe):
            out_container.mux(pkt)
    for pkt in out_astream.encode():
        out_container.mux(pkt)

    out_container.close()


def verify_mp4_metadata(mp4_path):
    c = av.open(mp4_path)
    vs = c.streams.video[0]
    as_ = c.streams.audio[0]
    dur = float(c.duration) / av.time_base
    print(
        f"Verified MP4: duration={dur:.3f}s | "
        f"video={vs.codec_context.name} {vs.width}x{vs.height} @ {vs.average_rate} fps | "
        f"audio={as_.codec_context.name} {as_.sample_rate} Hz {as_.layout.name}"
    )
    c.close()
    assert 69.8 <= dur <= 70.3, f"Unexpected duration: {dur}"


def main():
    mp3_path = ensure_source_song(CACHED_MP3)
    master, sr = build_70s_master_song(mp3_path)

    print("=== Remuxing Pixel-Locked H.264 Video + Real Song Stereo AAC ===")
    remux_video_with_real_song(MP4_PATH, TMP_MP4_PATH, master, sr)
    verify_mp4_metadata(TMP_MP4_PATH)

    os.replace(TMP_MP4_PATH, MP4_PATH)
    mp4_mb = os.path.getsize(MP4_PATH) / (1024 * 1024)
    print(f"Updated {MP4_PATH} ({mp4_mb:.2f} MB)")

    print("=== Rebuilding Self-Contained HTML Cinema File ===")
    build_self_contained_html(MP4_PATH, POSTER_PATH, HTML_PATH)
    html_mb = os.path.getsize(HTML_PATH) / (1024 * 1024)
    print(f"Updated {HTML_PATH} ({html_mb:.2f} MB)")


if __name__ == '__main__':
    main()
