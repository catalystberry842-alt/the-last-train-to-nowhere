# THE LAST TRAIN TO NOWHERE

An original 70-second (24 FPS, 16:9) cinematic pixel-art animated short film with synchronized original stereo soundtrack, delivered as a single self-contained HTML file.

## Direct Raw HTML Download

Download or save the complete self-contained film directly:
- **Raw HTML**: `https://raw.githubusercontent.com/catalystberry842-alt/the-last-train-to-nowhere/main/the_last_train_to_nowhere.html`

Open `the_last_train_to_nowhere.html` in any modern desktop or mobile browser and click Play (press `F` or double-click for fullscreen, `Space` to pause/resume).

## Production Architecture

- `pixel_core.py` — Native `480×270` integer pixel-art engine with vectorized Bayer 4×4 ordered dithering, volumetric pixel light cones/sunbeams, scanline-rippled reflections, brickwork/ivy/cloud shaders, and bespoke 7×9 serif display pixel typography.
- `sprites.py` — Hand-crafted pixel-art character sprites (Ren, Grandfather, childhood memory passengers), macro 3D-flipping vintage railway ticket, and heritage steam locomotive & coaches.
- `scenes_part1.py` & `scenes_part2.py` — All 10 directed cinematic shots (`1,680` frames @ `24 FPS`) with natural, lifelike, balanced color palettes.
- `audio_engine.py` — Original 70-second stereo soundtrack & synchronized foley (felt concert piano, chamber strings, formant choir pad, celesta, 3-chime vintage train horn, rain, footsteps, locomotive rumble/sparks/steam, and stereo FFT hall reverb).
- `build_film.py` — Master renderer, 2× pixel-locked H.264/AAC muxer (`960×540`), and self-contained private-cinema HTML assembler.
- `verify_cinema.py` — Automated Playwright headless Chromium QA for desktop and mobile viewports.
