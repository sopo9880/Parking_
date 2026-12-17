"""No video/data input. Render the offline aggregate HTML itself; new output only with --render."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
import tempfile

REPORT = Path(__file__).resolve().parents[1] / "reports/evidence-bridge"
INDEX = REPORT / "index.html"
MOVIE = REPORT / "comparison.mp4"
SIZES = [(1600, 900), (1280, 800), (844, 390), (390, 844), (320, 740)]
ROUTE = [(0, {}), (1, {}), (2, {}), (3, {"geo": "B"}), (3, {"geo": "T"}), (4, {}),
         (5, {"period": "early"}), (5, {"period": "late"}), (6, {})]
DURATION = 6
FPS = 12


def insert(refresh):
    data = json.loads((REPORT/"metrics.json").read_bytes())
    data["audit"] = json.loads((REPORT/"audit.json").read_bytes())
    html = INDEX.read_text(encoding="utf8")
    match = re.search(r'<script id="record" type="application/json">(.*?)</script>', html, re.S)
    if refresh:
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        assert "<" not in body and ">" not in body
        html = html[:match.start(1)]+body+html[match.end(1):]
        INDEX.write_text(html, encoding="utf8", newline="\n")
        return insert(False)
    assert json.loads(match.group(1)) == data
    return data


def control(page, tab, settings):
    page.locator(f'[data-page="{tab}"]').click()
    for key, choice in settings.items():
        page.locator(f'[data-set="{key}"][data-value="{choice}"]').click()
    page.mouse.move(1, 1)
    page.evaluate("() => {scrollTo(0,0);document.activeElement.blur()}")


def verify(page, tab, data):
    page.locator(f'[data-page="{tab}"][aria-current="page"]').wait_for()
    w, h, width, height, clipped = page.evaluate("""()=>[innerWidth,innerHeight,
      document.documentElement.scrollWidth, document.documentElement.scrollHeight,
      [...document.querySelectorAll('main,article,.card,.shell,aside,h1,.metrics section,button,nav')]
      .filter(n=>n.scrollWidth>n.clientWidth+2).map(n=>[n.tagName,n.className])]""")
    assert width <= w and not clipped, (tab, width, w, clipped)
    if w == SIZES[0][0]:
        assert height <= h+1, (tab, h, height)
        assert page.evaluate("()=>[...document.querySelectorAll('.tablebox')].every(x=>x.scrollWidth<=x.clientWidth)")
    text = page.locator("main").inner_text()
    assert not any(q in text for q in ("NaN", "null", "undefined", "[object", "Infinity", "@@"))
    st = page.evaluate("()=>state")
    fields = data["series"]["methods"][st["arm"]]
    if tab == 0:
        assert f'{fields["overall"]["mae"]:.3f}대' in text and f'{fields["exact_triple"]} / 124' in text
    if tab == 1:
        assert f'{fields["overall"]["spurious"]} / 338' in text
    if tab == 2:
        assert f'{data["diagnostic"]["extended"]["triple_panel_switch"]} / 124' in text
    if tab == 3:
        value = data["places"]["methods"][st["geo"]]
        assert f'{value["added"]["n"]} 쌍' in text and f'{value["all"]["unverified_collapse"]:,}회' in text
    if tab == 4:
        assert f'{data["places"]["methods"]["T"]["all"]["mae"]:.3f}' in text
    if tab == 5:
        view = data["series"]["transfer"][st["period"]]["M"]
        count = view["triples"][st["subset"]]
        assert f'{count["joint"]} / {count["n"]:,}' in text and f'{view[st["subset"]]["f1"]:.3f}' in text
    if tab == 6:
        assert f'{data["audit"]["places"]["scored_counts"]:,}개' in text


def browser(data, render, folder):
    from playwright.sync_api import sync_playwright
    errors = []
    checked = 0
    with sync_playwright() as driver:
        edge = driver.chromium.launch(channel="msedge", headless=True)
        page = edge.new_page(offline=True, device_scale_factor=1, reduced_motion="reduce")
        page.set_default_timeout(8000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: None if r.url == INDEX.as_uri() else errors.append("non-document request"))
        page.goto(INDEX.as_uri(), wait_until="load")
        page.evaluate("document.fonts.ready")
        for w, h in SIZES:
            page.set_viewport_size({"width": w, "height": h})
            for tab in range(7):
                choices = [{}]
                if tab in (0, 1):
                    choices = [{"arm": k} for k in "SDHUM"]
                if tab == 3:
                    choices = [{"geo": k} for k in ("R", "O", "Y", "N", "B", "TN", "T")]
                if tab == 5:
                    choices = [{"period": p, "subset": k} for p in ("early", "late") for k in ("all", "files")]
                for choice in choices:
                    control(page, tab, choice)
                    verify(page, tab, data)
                    checked += 1
            print("Verified", w, h, checked, flush=True)
        page.keyboard.press("ArrowRight")
        verify(page, 0, data)
        page.locator("#prev").click()
        verify(page, 6, data)
        page.locator("#next").click()
        verify(page, 0, data)
        page.keyboard.press("ArrowLeft")
        verify(page, 6, data)
        if render:
            page.set_viewport_size({"width": SIZES[0][0], "height": SIZES[0][1]})
            page.reload()
            page.evaluate("document.fonts.ready")
            for i, (tab, options) in enumerate(ROUTE):
                control(page, tab, options)
                verify(page, tab, data)
                frame = page.screenshot(animations="disabled")
                (folder/f"{i:02d}.png").write_bytes(frame)
                if i == 0:
                    (REPORT/"overview.png").write_bytes(frame)
                if i == 4:
                    (REPORT/"links.png").write_bytes(frame)
        edge.close()
    if errors:
        raise AssertionError(errors)
    return checked


def encode(folder):
    # Exactly six seconds per real dashboard view; no camera footage and no audio input.
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", "1/"+str(DURATION),
           "-i", str(folder / "%02d.png"), "-map_metadata", "-1", "-an", "-vf", f"fps={FPS}",
           "-c:v", "libx264", "-threads", "4", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(MOVIE)]
    subprocess.run(cmd, check=True)


def probe():
    stream, = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(MOVIE)]))["streams"]
    w, h = SIZES[0]
    n = len(ROUTE)*DURATION*FPS
    assert (stream["codec_name"], stream["width"], stream["height"], stream["pix_fmt"]) == (
        "h264", w, h, "yuv420p")
    assert int(stream["nb_frames"]) == n and float(stream["duration"]) == len(ROUTE)*DURATION
    assert stream["avg_frame_rate"] == f"{FPS}/1"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(MOVIE),
                    "-f", "null", "-"], check=True)
    control = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(MOVIE),
                    "-vf", f"fps=1/{DURATION},scale=320:180,format=gray", "-f", "rawvideo", "-"])
    gray = 320*180
    assert len(control) == len(ROUTE)*gray
    frames = [control[i:i+gray] for i in range(0, len(control), gray)]
    assert len(set(frames)) == len(ROUTE)
    return dict(width=w, height=h, fps=FPS, duration_seconds=len(ROUTE)*DURATION,
                decoded=n, chapters=len(ROUTE), streams=1, audio=False, codec="h264",
                sha256=sha256(MOVIE.read_bytes()).hexdigest())


def main():
    ap = ArgumentParser()
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    data = insert(args.render)
    with tempfile.TemporaryDirectory(prefix="eb01-board-") as tmp:
        folder = Path(tmp)
        count = browser(data, args.render, folder)
        if args.render:
            encode(folder)
    status = dict(windows=SIZES, page_checks=count, navigation=4, external_requests=0, **probe())
    info = REPORT/"media.json"
    if args.render:
        info.write_text(json.dumps(status, indent=2)+"\n", encoding="utf8", newline="\n")
    assert json.loads(info.read_bytes()) == json.loads(json.dumps(status))
    print("Offline demo verified:", status)


if __name__ == "__main__":
    main()
