# THE LAST TRAIN TO NOWHERE

An original 70-second (24 FPS, 16:9) cinematic pixel-art animated short film with physics-driven animation, articulated 2-bone skeletal pixel characters, natural lifelike color palettes, and a synchronized studio-recorded orchestral & piano soundtrack.

## Direct Links

- **Direct MP4 Download**: https://raw.githubusercontent.com/catalystberry842-alt/the-last-train-to-nowhere/main/the_last_train_to_nowhere.mp4
- **Watch Live HTML Cinema (GitHub Pages)**: https://catalystberry842-alt.github.io/the-last-train-to-nowhere/the_last_train_to_nowhere.html
- **MP4 File Page**: https://github.com/catalystberry842-alt/the-last-train-to-nowhere/blob/main/the_last_train_to_nowhere.mp4

## Music Credit

- **"Rains Will Fall"** Kevin MacLeod ([incompetech.com](https://incompetech.com/)) — Licensed under Creative Commons: By Attribution 4.0 License (http://creativecommons.org/licenses/by/4.0/). Edited seamlessly into a 70-second film cut via `mix_real_song.py`.

## Production Architecture

- `physics_sim.py` — Deterministic fixed-timestep physics engine: coherent `WindField`, multi-node `VerletChain` cloth/scarf/hair/ivy inertia simulation, zero-foot-sliding `LocomotionBody`, heavy `TrainPhysicsBody` (braking friction, leaf-spring pitch/heave suspension & wheel-locked rotation), `BallisticSparkSystem` (gravity & ground bounce), `SteamPlumeSystem`, `RainAndRippleSystem`, `AerodynamicPetalSystem`, and `BalloonPendulum`.
- `rig_animator.py` — Articulated 2-bone IK/FK pixel-art character rigs (`RenRig`, `RenBackRig`, `GrandfatherRig`, and animated Shot 6 passengers) with grounded feet, anticipation/follow-through, overlapping secondary cloth/hair motion, blinking, head turns, and physical object interaction.
- `pixel_core.py` — Native `480×270` integer pixel-art engine with vectorized Bayer 4×4 ordered dithering, volumetric pixel light cones/sunbeams, scanline-rippled reflections, brickwork/cloud shaders, and bespoke 7×9 serif display pixel typography.
- `scenes_part1.py` & `scenes_part2.py` — All 10 directed cinematic shots (`1,680` frames @ `24 FPS`) with natural, vibrant color palettes.
- `mix_real_song.py` — Beat- and chroma-locked 70.0s film editor for *"Rains Will Fall"* (Kevin MacLeod, CC-BY 4.0), lossless H.264 video packet remuxer (`48 kHz` stereo AAC), and HTML cinema rebuilder.
- `build_film.py` — Master renderer, 2× pixel-locked H.264/AAC muxer (`960×540`), and self-contained private-cinema HTML assembler.
- `verify_cinema.py` — Automated Playwright headless Chromium QA for desktop and mobile viewports.
