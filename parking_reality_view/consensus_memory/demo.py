"""Reproduce the Korean briefing and moving synthetic trace entirely from published aggregates, no CCTV inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "reports/consensus-memory"
HTML, VIDEO = REPORT / "index.html", REPORT / "comparison.mp4"
SIZES = [(1600, 900), (1280, 720), (1024, 768), (768, 1024), (390, 844), (360, 800)]
SLIDES, SECONDS, FPS = 8, 12, 24


def html():
    data = json.loads((REPORT / "metrics.json").read_bytes())
    inline = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    assert "<" not in inline and "://" not in inline
    trace = json.loads((REPORT / "fixture.json").read_bytes())
    assert len(trace) == 24 and all(len(x) == 3 and set(x) <= {0, 1, 2} for x in trace)
    template = (HERE / "brief.html").read_text(encoding="utf-8")
    return template.replace("__METRICS__", inline).replace("__FIXTURE__", json.dumps(trace))


def capture(folder, publish):
    from playwright.sync_api import sync_playwright
    issues, checked = [], 0
    with sync_playwright() as pw:
        edge = pw.chromium.launch(channel="msedge", headless=True)
        page = edge.new_page(offline=True, reduced_motion="reduce", device_scale_factor=1)
        page.on("pageerror", lambda exc: issues.append(str(exc)))
        page.on("request", lambda req: None if req.url.startswith("file:") else issues.append("external request"))
        page.set_default_timeout(6000)
        page.goto(HTML.as_uri())
        page.evaluate("document.fonts.ready")

        def check(i, width, height, mode=""):
            nonlocal checked
            geom = page.evaluate("""() => {
                const root = document.documentElement, v = document.getElementById('view');
                const spill = [...v.querySelectorAll('div,p,td,th,button,h1,h2,h3')].filter(
                    e => e.clientWidth && e.scrollWidth > e.clientWidth + 2).map(e=>e.tagName);
                return [root.scrollWidth,root.scrollHeight,v.textContent.length,spill,step];
            }""")
            if (geom[0] > width+1 or width >= 1280 and geom[1] > height+1 or not geom[2]
                    or geom[3] or geom[4] != i):
                issues.append([i, width, height, mode, geom])
            checked += 1

        for w, h in SIZES:
            page.set_viewport_size(dict(width=w, height=h))
            for i in range(SLIDES):
                page.locator(f'[data-step="{i}"]').click()
                check(i, w, h)
                if (w, h) == SIZES[0]:
                    shot = page.screenshot(path=folder / f"{i:02d}.png")
                    if publish and i in (0, 1, 5):
                        (REPORT / {0:"field.png", 1:"trace.png", 5:"witness.png"}[i]).write_bytes(shot)
                    if i == 1:
                        for k in range(24):
                            page.evaluate("k=>draw(k)", k)
                            page.screenshot(path=folder / f"trace{k:02d}.png")
                            check(i, w, h, "trace")
                        page.evaluate("draw(7)")
                if w == 390 and i in (0, 2):
                    page.screenshot(path=folder / f"small{i}.png", full_page=True)
                for mode in page.locator("[data-mode]").evaluate_all("a => a.map(b=>b.dataset.mode)"):
                    page.locator(f'[data-mode="{mode}"]').click()
                    check(i, w, h, mode)
            page.keyboard.press("ArrowRight")
            assert page.evaluate("step") == 0
            page.keyboard.press("ArrowLeft")
            assert page.evaluate("step") == SLIDES - 1
            page.locator("#next").click()
            assert page.evaluate("step") == 0
            page.locator("#back").click()
            assert page.evaluate("step") == SLIDES - 1
        edge.close()
    print("Screen checks:", checked, "issues:", issues[:10], flush=True)
    assert checked == len(SIZES)*(SLIDES+5)+24 and not issues


def movie(folder):
    import shutil
    stages = folder/"film"
    stages.mkdir(exist_ok=True)
    for i in range(SLIDES):
        for t in range(24):
            image = folder / (f"trace{t:02d}.png" if i == 1 else f"{i:02d}.png")
            shutil.copyfile(image, stages/f"{24*i+t:03d}.png")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", "2",
                   "-start_number", "0", "-i", str(stages / "%03d.png"), "-map_metadata", "-1",
                   "-an", "-vf", "fps="+str(FPS), "-frames:v", str(FPS*SECONDS*SLIDES),
                   "-c:v", "libx264", "-threads", "4", "-preset", "medium", "-crf", "15",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(VIDEO)], check=True)


def verify():
    assert HTML.read_bytes() == html().encode()
    stream, = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(VIDEO)]))["streams"]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == SIZES[0]
    assert stream["avg_frame_rate"] == f"{FPS}/1"
    assert float(stream["duration"]) == SLIDES*SECONDS and int(stream["nb_frames"]) == SLIDES*SECONDS*FPS
    subprocess.run(["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-i", str(VIDEO),
                    "-f", "null", "-"], check=True)
    sample = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(VIDEO), "-vf",
                                     f"fps=1/{SECONDS},scale=320:180,format=gray", "-f", "rawvideo", "-"])
    chunk = 320*180
    assert len(sample) == SLIDES * chunk
    assert len({hashlib.sha256(sample[i:i+chunk]).digest() for i in range(0, len(sample), chunk)}) == SLIDES
    trace = subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(SECONDS), "-t", str(SECONDS),
                                    "-i", str(VIDEO), "-vf", "fps=2,scale=640:360,format=gray",
                                    "-f", "rawvideo", "-"])
    stride = 640*360
    assert len(trace) == 24 * stride
    assert len({trace[i:i+stride] for i in range(0, len(trace), stride)}) == 24
    print("Verified aggregate page, H.264, 1600x900, 96 s / 2304 frames, silent, 8 screens, 24 trace states")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", action="store_true", help="Save preview only in the external work area")
    cli.add_argument("--render", action="store_true", help="Rebuild the public HTML and MP4 from metrics")
    cli.add_argument("--check-ui", action="store_true", help="Read-only layout check of the existing HTML")
    args = cli.parse_args()
    if args.preview or args.render or args.check_ui:
        scratch = Path(os.getenv("CM_WORK", Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))
                          / "ParkingConsensusMemory20261217")).resolve()
        if any((p / ".git").exists() for p in [scratch, *scratch.parents]):
            raise ValueError("Use an external staging folder")
        work = scratch / "preview"
        work.mkdir(parents=True, exist_ok=True)
        if args.preview:
            HTML = work / "test.html"
        if args.render or args.preview:
            HTML.write_text(html(), encoding="utf8", newline="\n")
        capture(work, args.render)
        if args.render:
            movie(work)
    if not args.preview:
        verify()
