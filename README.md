# THE LAST TRAIN TO NOWHERE

An original 70-second (24 FPS, 16:9) cinematic pixel-art animated short film with physics-driven animation, articulated 2-bone skeletal pixel characters, natural lifelike color palettes, and original synchronized stereo soundtrack.

## Direct Links

- **Direct MP4 Download**: https://raw.githubusercontent.com/catalystberry842-alt/the-last-train-to-nowhere/main/the_last_train_to_nowhere.mp4
- **Watch Live HTML Cinema (GitHub Pages)**: https://catalystberry842-alt.github.io/the-last-train-to-nowhere/the_last_train_to_nowhere.html
- **MP4 File Page**: https://github.com/catalystberry842-alt/the-last-train-to-nowhere/blob/main/the_last_train_to_nowhere.mp4

## Production Architecture

- `physics_sim.py` — Deterministic fixed-timestep physics engine: coherent `WindField`, multi-node `VerletChain` cloth/scarf/hair/ivy inertia simulation, zero-foot-sliding `LocomotionBody`, heavy `TrainPhysicsBody` (braking friction, leaf-spring pitch/heave suspension & wheel-locked rotation), `BallisticSparkSystem` (gravity & ground bounce), `SteamPlumeSystem`, `RainAndRippleSystem`, `AerodynamicPetalSystem`, and `BalloonPendulum`.
- `rig_animator.py` — Articulated 2-bone IK/FK pixel-art character rigs (`RenRig`, `RenBackRig`, `GrandfatherRig`, and animated Shot 6 passengers) with grounded feet, anticipation/follow-through, overlapping secondary cloth/hair motion, blinking, head turns, and physical object interaction.
- `pixel_core.py` — Native `480×270` integer pixel-art engine with vectorized Bayer 4×4 ordered dithering, volumetric pixel light cones/sunbeams, scanline-rippled reflections, brickwork/cloud shaders, and bespoke 7×9 serif display pixel typography.
- `scenes_part1.py` & `scenes_part2.py` — All 10 directed cinematic shots (`1,680` frames @ `24 FPS`) with natural, vibrant color palettes.
- `audio_engine.py` — Original 70-second stereo soundtrack & synchronized foley (felt concert piano, chamber strings, formant choir pad, celesta, 3-chime vintage train horn, rain, footsteps, locomotive rumble/sparks/steam, and stereo FFT hall reverb).
- `build_film.py` — Master renderer, 2× pixel-locked H.264/AAC muxer (`960×540`), and self-contained private-cinema HTML assembler.
- `verify_cinema.py` — Automated Playwright headless Chromium QA for desktop and mobile viewports.
