"""
build_film.py — Complete Master Render, PyAV H.264/AAC Muxer & Self-Contained Cinema HTML Builder
Renders all 1,680 frames (70.0s @ 24 FPS) of "THE LAST TRAIN TO NOWHERE" at native 480x270,
upscales 2x nearest-neighbor to 960x540 (1:1 yuv420p chroma lock per logical pixel!),
synthesizes the synchronized 70.0s stereo soundtrack, muxes to MP4, and embeds into a
single self-contained private-cinema HTML file.
"""

import os
import sys
import time
import wave
import base64
import fractions
import numpy as np
from PIL import Image
import av

BASE_DIR = '/home/antigravity/the-last-train-to-nowhere'
sys.path.insert(0, BASE_DIR)

from pixel_core import W, H, crossfade
from scenes_part1 import (
    Shot1ForgottenCity, Shot2TheTicket, Shot3TheJourney,
    Shot4TheStation, Shot5TheArrival
)
from scenes_part2 import (
    Shot6ThePassengers, Shot7TheRevelation, Shot8FinalDestination,
    Shot9TheReunion, Shot10TheLastTrain
)
from audio_engine import build_soundtrack, SR

FPS = 24
OUT_W, OUT_H = W * 2, H * 2  # 960x540 exact 2x nearest-neighbor pixel lock!


def upscale_2x_nearest(frame_rgb):
    """Exact 2x integer nearest-neighbor upscale (480x270 -> 960x540) for zero yuv420p chroma bleed."""
    return np.repeat(np.repeat(frame_rgb, 2, axis=0), 2, axis=1)


def render_and_encode(mp4_path, wav_path):
    t_start = time.time()
    print("=== Step 1: Synthesizing 70.0s Original Stereo Soundtrack ===")
    build_soundtrack(wav_path)

    print("=== Step 2: Initializing 10 Cinematic Shots ===")
    # (name, shot_obj, n_frames, xfade_in_frames)
    # Total frames = 168+144+168+168+168+168+192+192+192+120 = 1680 frames = exactly 70.000s @ 24 FPS!
    shots = [
        ("Shot 1: The Forgotten City",    Shot1ForgottenCity(),    168, 0),
        ("Shot 2: The Ticket",            Shot2TheTicket(),        144, 6),
        ("Shot 3: The Journey",           Shot3TheJourney(),       168, 8),
        ("Shot 4: The Station",           Shot4TheStation(),       168, 8),
        ("Shot 5: The Arrival",           Shot5TheArrival(),       168, 0),
        ("Shot 6: The Passengers",        Shot6ThePassengers(),    168, 6),
        ("Shot 7: The Revelation",        Shot7TheRevelation(),    192, 0),
        ("Shot 8: The Final Destination", Shot8FinalDestination(), 192, 10),
        ("Shot 9: The Reunion",           Shot9TheReunion(),       192, 0),
        ("Shot 10: The Last Train",       Shot10TheLastTrain(),    120, 6),
    ]
    total_frames = sum(s[2] for s in shots)
    assert total_frames == 1680, f"Expected 1680 frames, got {total_frames}"

    print(f"=== Step 3: Rendering {total_frames} Master Pixel-Art Frames & Muxing H.264/AAC MP4 ===")
    container = av.open(mp4_path, mode='w', options={'movflags': '+faststart'})

    vstream = container.add_stream('libx264', rate=FPS)
    vstream.width = OUT_W
    vstream.height = OUT_H
    vstream.pix_fmt = 'yuv420p'
    vstream.options = {
        'crf': '18',
        'preset': 'medium',
        'tune': 'animation',
        'profile:v': 'high',
        'level': '4.0',
    }

    astream = container.add_stream('aac', rate=SR)
    astream.layout = 'stereo'
    astream.bit_rate = 160000

    # Collect 20 random/audit frames across all 10 shots for final visual QC!
    audit_frames = []
    poster_frame = None
    prev_tail_frame = None
    global_f = 0

    for s_idx, (title, obj, n_frames, xfade_n) in enumerate(shots):
        ts = time.time()
        # Pick 2 distinct audit frame indices per shot
        audit_picks = {int(n_frames * 0.28), int(n_frames * 0.78)}
        last_raw = None

        for lf in range(n_frames):
            raw = obj.render(lf, n_frames)
            last_raw = raw

            # Apply smooth cinematic crossfade with previous shot's tail frame if configured
            if xfade_n > 0 and lf < xfade_n and prev_tail_frame is not None:
                alpha = (lf + 1) / float(xfade_n + 1)
                out_raw = crossfade(prev_tail_frame, raw, alpha)
            else:
                out_raw = raw

            if lf in audit_picks:
                audit_frames.append((s_idx, lf, out_raw.copy()))
            # Hero poster frame: Shot 7 cosmic ocean train OR Shot 4 glowing NOWHERE station!
            # Let's use Shot 4 glowing NOWHERE station with headlights (atmospheric mysterious preview!)
            if s_idx == 3 and lf == 142:
                poster_frame = out_raw.copy()

            up = upscale_2x_nearest(out_raw)
            vframe = av.VideoFrame.from_ndarray(up, format='rgb24')
            vframe.pts = global_f
            vframe.time_base = fractions.Fraction(1, FPS)
            for pkt in vstream.encode(vframe):
                container.mux(pkt)
            global_f += 1

        prev_tail_frame = last_raw.copy()
        print(f"  [{s_idx + 1:02d}/10] {title:<32} ({n_frames}f) in {time.time() - ts:.2f}s")

    # Flush video encoder
    for pkt in vstream.encode():
        container.mux(pkt)

    # Mux stereo audio from mastered WAV
    print("=== Step 4: Encoding Synchronized AAC Stereo Audio ===")
    with wave.open(wav_path, 'rb') as wf:
        raw_pcm = wf.readframes(wf.getnframes())
    pcm_i16 = np.frombuffer(raw_pcm, dtype=np.int16).reshape(-1, 2)
    # Feed audio in 1024-sample stereo frames (planar float32 for AAC encoder)
    chunk = 1024
    pts_a = 0
    for i in range(0, len(pcm_i16), chunk):
        seg = pcm_i16[i:i + chunk]
        if len(seg) == 0:
            break
        # Planar float32 shape (2, N)
        f32 = (seg.T.astype(np.float32) / 32768.0).copy()
        aframe = av.AudioFrame.from_ndarray(f32, format='fltp', layout='stereo')
        aframe.sample_rate = SR
        aframe.pts = pts_a
        aframe.time_base = fractions.Fraction(1, SR)
        pts_a += len(seg)
        for pkt in astream.encode(aframe):
            container.mux(pkt)
    for pkt in astream.encode():
        container.mux(pkt)

    container.close()

    # Save visual audit contact sheets (Shots 1-5 & Shots 6-10) + poster PNG!
    rows_a = [np.hstack([audit_frames[i * 2][2], audit_frames[i * 2 + 1][2]]) for i in range(5)]
    rows_b = [np.hstack([audit_frames[i * 2][2], audit_frames[i * 2 + 1][2]]) for i in range(5, 10)]
    Image.fromarray(np.vstack(rows_a)).save(os.path.join(BASE_DIR, 'audit_final_1_5.png'))
    Image.fromarray(np.vstack(rows_b)).save(os.path.join(BASE_DIR, 'audit_final_6_10.png'))
    if poster_frame is not None:
        Image.fromarray(upscale_2x_nearest(poster_frame)).save(os.path.join(BASE_DIR, 'poster.png'))

    mp4_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    print(f"=== MP4 Complete: {mp4_path} ({mp4_mb:.2f} MB) in {time.time() - t_start:.1f}s ===")
    return poster_frame


def build_self_contained_html(mp4_path, poster_path, html_path):
    """Assemble the single, self-contained private cinema HTML file with crisp pixel-locked canvas playback."""
    with open(mp4_path, 'rb') as f:
        mp4_b64 = base64.b64encode(f.read()).decode('ascii')
    with open(poster_path, 'rb') as f:
        poster_b64 = base64.b64encode(f.read()).decode('ascii')

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>THE LAST TRAIN TO NOWHERE</title>
<style>
  *, *::before, *::after {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 100%;
    height: 100%;
    background: #000000;
    overflow: hidden;
    user-select: none;
    -webkit-user-select: none;
    touch-action: manipulation;
  }}
  #cinema {{
    position: fixed;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #000000;
  }}
  #cinema.hide-cursor {{
    cursor: none;
  }}
  #stage {{
    position: relative;
    width: 100vw;
    height: 56.25vw;
    max-height: 100vh;
    max-width: 177.7778vh;
    background: #000000;
    overflow: hidden;
    box-shadow: 0 0 80px rgba(0, 0, 0, 0.95);
  }}
  #screen {{
    display: block;
    width: 100%;
    height: 100%;
    background: #000000;
    image-rendering: -moz-crisp-edges;
    image-rendering: -webkit-crisp-edges;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }}
  #poster {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    image-rendering: pixelated;
    filter: brightness(0.42) contrast(1.06);
    transition: opacity 0.85s ease;
    pointer-events: none;
  }}
  #poster.hidden {{
    opacity: 0;
  }}
  #video {{
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
    pointer-events: none;
  }}
  #play-overlay {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle at center, rgba(0,0,0,0.08) 0%, rgba(0,0,0,0.58) 100%);
    transition: opacity 0.65s ease;
    z-index: 10;
  }}
  #play-overlay.hidden {{
    opacity: 0;
    pointer-events: none;
  }}
  #play-btn {{
    width: clamp(56px, 7.5vw, 84px);
    height: clamp(56px, 7.5vw, 84px);
    border-radius: 50%;
    border: 1.5px solid rgba(255, 232, 184, 0.42);
    background: rgba(8, 10, 18, 0.52);
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    outline: none;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                border-color 0.28s ease,
                background 0.28s ease,
                box-shadow 0.28s ease;
    box-shadow: 0 0 32px rgba(0, 0, 0, 0.65);
  }}
  #play-btn:hover, #play-btn:focus-visible {{
    transform: scale(1.07);
    border-color: rgba(255, 224, 148, 0.85);
    background: rgba(16, 20, 32, 0.72);
    box-shadow: 0 0 36px rgba(255, 206, 118, 0.22);
  }}
  #play-btn:active {{
    transform: scale(0.97);
  }}
  #play-icon {{
    width: 34%;
    height: 34%;
    margin-left: 6%;
    fill: rgba(255, 240, 206, 0.92);
  }}
  #replay-icon {{
    display: none;
    width: 38%;
    height: 38%;
    fill: none;
    stroke: rgba(255, 240, 206, 0.92);
    stroke-width: 2.1;
    stroke-linecap: round;
    stroke-linejoin: round;
  }}
  #play-btn.ended #play-icon {{ display: none; }}
  #play-btn.ended #replay-icon {{ display: block; }}
  #fs-btn {{
    position: absolute;
    right: 14px;
    bottom: 14px;
    width: 30px;
    height: 30px;
    border: none;
    background: transparent;
    cursor: pointer;
    opacity: 0.38;
    transition: opacity 0.35s ease;
    z-index: 12;
    padding: 5px;
    outline: none;
  }}
  #fs-btn:hover {{
    opacity: 0.82;
  }}
  #fs-btn.hidden {{
    opacity: 0;
    pointer-events: none;
  }}
  #fs-btn svg {{
    width: 100%;
    height: 100%;
    stroke: rgba(255, 240, 210, 0.85);
    stroke-width: 1.8;
    fill: none;
  }}
</style>
</head>
<body>
<div id="cinema">
  <div id="stage">
    <canvas id="screen" width="960" height="540"></canvas>
    <img id="poster" src="data:image/png;base64,{poster_b64}" alt="" />
    <video id="video" playsinline webkit-playsinline preload="auto"></video>
    <div id="play-overlay">
      <button id="play-btn" aria-label="Play film">
        <svg id="play-icon" viewBox="0 0 24 24"><polygon points="6,4 20,12 6,20"></polygon></svg>
        <svg id="replay-icon" viewBox="0 0 24 24">
          <path d="M3 12a9 9 0 1 0 3-6.7L3 8"></path>
          <polyline points="3 3 3 8 8 8"></polyline>
        </svg>
      </button>
    </div>
    <button id="fs-btn" aria-label="Fullscreen" title="Fullscreen (F)">
      <svg viewBox="0 0 24 24">
        <polyline points="4 9 4 4 9 4"></polyline>
        <polyline points="20 9 20 4 15 4"></polyline>
        <polyline points="4 15 4 20 9 20"></polyline>
        <polyline points="20 15 20 20 15 20"></polyline>
      </svg>
    </button>
  </div>
</div>

<script>
(function () {{
  const FILM_B64 = "{mp4_b64}";

  function b64ToBlobUrl(b64, mime) {{
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return URL.createObjectURL(new Blob([bytes], {{ type: mime }}));
  }}

  const cinema  = document.getElementById('cinema');
  const stage   = document.getElementById('stage');
  const canvas  = document.getElementById('screen');
  const ctx     = canvas.getContext('2d', {{ alpha: false }});
  const video   = document.getElementById('video');
  const poster  = document.getElementById('poster');
  const overlay = document.getElementById('play-overlay');
  const playBtn = document.getElementById('play-btn');
  const fsBtn   = document.getElementById('fs-btn');

  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const blobUrl = b64ToBlobUrl(FILM_B64, 'video/mp4');
  video.src = blobUrl;
  video.load();

  let playing = false;
  let cursorTimer = null;
  let rafId = null;

  function drawFrame() {{
    if (video.readyState >= 2) {{
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }}
  }}

  function scheduleNextFrame() {{
    if (!playing) return;
    if ('requestVideoFrameCallback' in video) {{
      video.requestVideoFrameCallback(function () {{
        drawFrame();
        scheduleNextFrame();
      }});
    }} else {{
      rafId = requestAnimationFrame(function () {{
        drawFrame();
        scheduleNextFrame();
      }});
    }}
  }}

  function setCursorIdle() {{
    clearTimeout(cursorTimer);
    cinema.classList.remove('hide-cursor');
    if (playing) {{
      cursorTimer = setTimeout(function () {{
        if (playing) cinema.classList.add('hide-cursor');
      }}, 1400);
    }}
  }}

  function startFilm() {{
    if (video.ended) {{
      video.currentTime = 0;
    }}
    playBtn.classList.remove('ended');
    poster.classList.add('hidden');
    overlay.classList.add('hidden');
    fsBtn.classList.add('hidden');

    const p = video.play();
    if (p && typeof p.then === 'function') {{
      p.then(function () {{
        playing = true;
        drawFrame();
        scheduleNextFrame();
        setCursorIdle();
      }}).catch(function () {{
        overlay.classList.remove('hidden');
        fsBtn.classList.remove('hidden');
      }});
    }} else {{
      playing = true;
      drawFrame();
      scheduleNextFrame();
      setCursorIdle();
    }}
  }}

  function pauseFilm() {{
    playing = false;
    if (rafId) cancelAnimationFrame(rafId);
    video.pause();
    cinema.classList.remove('hide-cursor');
    overlay.classList.remove('hidden');
    fsBtn.classList.remove('hidden');
  }}

  function toggleFullscreen() {{
    if (!document.fullscreenElement && !document.webkitFullscreenElement) {{
      if (cinema.requestFullscreen) cinema.requestFullscreen();
      else if (cinema.webkitRequestFullscreen) cinema.webkitRequestFullscreen();
    }} else {{
      if (document.exitFullscreen) document.exitFullscreen();
      else if (document.webkitExitFullscreen) document.webkitExitFullscreen();
    }}
  }}

  playBtn.addEventListener('click', function (e) {{
    e.stopPropagation();
    startFilm();
  }});

  stage.addEventListener('click', function () {{
    if (playing) pauseFilm();
  }});

  stage.addEventListener('dblclick', function (e) {{
    e.preventDefault();
    toggleFullscreen();
  }});

  fsBtn.addEventListener('click', function (e) {{
    e.stopPropagation();
    toggleFullscreen();
  }});

  video.addEventListener('ended', function () {{
    playing = false;
    drawFrame(); // Hold final title frame cleanly on screen
    cinema.classList.remove('hide-cursor');
    setTimeout(function () {{
      if (!playing && video.ended) {{
        playBtn.classList.add('ended');
        overlay.classList.remove('hidden');
        fsBtn.classList.remove('hidden');
      }}
    }}, 1600);
  }});

  document.addEventListener('mousemove', setCursorIdle);
  document.addEventListener('keydown', function (e) {{
    if (e.code === 'Space' || e.code === 'Enter') {{
      e.preventDefault();
      if (playing) pauseFilm();
      else startFilm();
    }} else if (e.key === 'f' || e.key === 'F') {{
      e.preventDefault();
      toggleFullscreen();
    }}
  }});
}})();
</script>
</body>
</html>
"""
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    mb = os.path.getsize(html_path) / (1024 * 1024)
    print(f"=== Self-Contained Private Cinema HTML Ready: {html_path} ({mb:.2f} MB) ===")


if __name__ == '__main__':
    mp4_path = os.path.join(BASE_DIR, 'the_last_train_to_nowhere.mp4')
    wav_path = os.path.join(BASE_DIR, 'soundtrack.wav')
    poster_path = os.path.join(BASE_DIR, 'poster.png')
    html_path = os.path.join(BASE_DIR, 'the_last_train_to_nowhere.html')

    render_and_encode(mp4_path, wav_path)
    build_self_contained_html(mp4_path, poster_path, html_path)
