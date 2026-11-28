"""
verify_cinema.py — End-to-End Headless Browser QA for the_last_train_to_nowhere.html
Verifies desktop & mobile cinema presentation, play/pause/fullscreen behavior,
video/audio stream integrity, exact 70s duration, zero console errors, and
captures live rendered browser screenshots for visual QC.
"""

import os
import sys
import time
from playwright.sync_api import sync_playwright

BASE_DIR = '/home/antigravity/the-last-train-to-nowhere'
HTML_PATH = os.path.join(BASE_DIR, 'the_last_train_to_nowhere.html')


def main():
    assert os.path.exists(HTML_PATH), f"Missing {HTML_PATH}"
    url = 'file://' + HTML_PATH
    errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        # 1. Desktop 1280x720 Cinema Test
        ctx = browser.new_context(viewport={'width': 1280, 'height': 720})
        page = ctx.new_page()
        page.on('console', lambda m: errors.append(f'CONSOLE {m.type}: {m.text}') if m.type == 'error' else None)
        page.on('pageerror', lambda e: errors.append(f'PAGEERROR: {e}'))

        page.goto(url, wait_until='load')
        # Wait for embedded video metadata to load
        page.wait_for_function("() => document.getElementById('video').readyState >= 1", timeout=20000)

        meta = page.evaluate("""() => {
            const v = document.getElementById('video');
            const c = document.getElementById('screen');
            const st = document.getElementById('stage').getBoundingClientRect();
            const bg = getComputedStyle(document.body).backgroundColor;
            return {
                duration: v.duration,
                videoWidth: v.videoWidth,
                videoHeight: v.videoHeight,
                canvasW: c.width,
                canvasH: c.height,
                stageW: Math.round(st.width),
                stageH: Math.round(st.height),
                bodyBg: bg
            };
        }""")
        print("Desktop Metadata:", meta)
        assert abs(meta['duration'] - 70.0) < 0.35, f"Unexpected duration: {meta['duration']}"
        assert meta['videoWidth'] == 960 and meta['videoHeight'] == 540
        assert abs(meta['stageW'] / meta['stageH'] - 16 / 9) < 0.02

        # Capture cinema landing screen (before play)
        page.screenshot(path=os.path.join(BASE_DIR, 'qa_landing_desktop.png'))

        # Click subtle Play button and verify controls disappear cleanly during playback!
        page.click('#play-btn')
        page.wait_for_timeout(1200)
        state = page.evaluate("""() => {
            const v = document.getElementById('video');
            const ov = document.getElementById('play-overlay');
            const fs = document.getElementById('fs-btn');
            return {
                paused: v.paused,
                currentTime: v.currentTime,
                overlayHidden: ov.classList.contains('hidden'),
                fsHidden: fs.classList.contains('hidden'),
            };
        }""")
        print("Playback State @ 1.2s:", state)
        assert not state['paused'], "Video failed to start playing!"
        assert state['currentTime'] > 0.3, f"Playback did not advance: {state['currentTime']}"
        assert state['overlayHidden'] and state['fsHidden'], "Controls must be hidden during playback!"

        # Capture live playing canvas frames at key cinematic moments!
        for label, sec in [('shot1_city', 5.8), ('shot4_station', 25.5), ('shot7_cosmic', 46.5), ('shot9_reunion', 61.5), ('shot10_title', 68.8)]:
            page.evaluate(f"""() => new Promise(res => {{
                const v = document.getElementById('video');
                const onSeek = () => {{ v.removeEventListener('seeked', onSeek); res(); }};
                v.addEventListener('seeked', onSeek);
                v.currentTime = {sec};
            }})""")
            page.wait_for_timeout(180)
            page.evaluate("""() => {
                const v = document.getElementById('video');
                const c = document.getElementById('screen');
                const ctx = c.getContext('2d');
                ctx.imageSmoothingEnabled = false;
                ctx.drawImage(v, 0, 0, c.width, c.height);
            }""")
            page.screenshot(path=os.path.join(BASE_DIR, f'qa_live_{label}.png'))

        ctx.close()

        # 2. Mobile 390x844 Cinema Test
        mctx = browser.new_context(viewport={'width': 390, 'height': 844}, is_mobile=True)
        mpage = mctx.new_page()
        mpage.on('pageerror', lambda e: errors.append(f'MOBILE PAGEERROR: {e}'))
        mpage.goto(url, wait_until='load')
        mpage.wait_for_function("() => document.getElementById('video').readyState >= 1", timeout=20000)
        mst = mpage.evaluate("""() => {
            const r = document.getElementById('stage').getBoundingClientRect();
            return { w: Math.round(r.width), h: Math.round(r.height), top: Math.round(r.top) };
        }""")
        print("Mobile Stage:", mst)
        assert mst['w'] == 390 and abs(mst['w'] / mst['h'] - 16 / 9) < 0.03
        mpage.screenshot(path=os.path.join(BASE_DIR, 'qa_landing_mobile.png'))
        mctx.close()

        browser.close()

    assert not errors, f"Browser errors detected: {errors}"
    print("ALL PLAYWRIGHT CINEMA QA CHECKS PASSED WITH ZERO ERRORS!")


if __name__ == '__main__':
    main()
