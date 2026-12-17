"""Offline, zero-camera-pixel AB01 explainer; use --render only while authoring."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
import subprocess

REPORT = Path(__file__).resolve().parent.parent/"reports/assignment-bounds"
HTML, POSTER, VIDEO = [REPORT/n for n in ("index.html","AB01.png","AB01.mp4")]
OPEN = '<script type="application/json" id="stats">'
STATES = [(0,0,7),(0,1,4),(0,0,4),(1,0,5),(1,1,5),(2,0,4),(2,1,5),(2,2,5),
          (3,0,7),(3,1,5),(4,0,6),(4,1,5),(5,0,8)]
TOTAL = sum(s for p,k,s in STATES)
SIZES = [(1600,900),(1280,720),(1024,768),(768,1024),(390,844),(360,800)]
FPS = 24


def payload():
    d = json.loads((REPORT/"metrics.json").read_bytes())["data"]
    o = d["primary"]["O"]
    e = d["audit"]["repeated"]["O_new"]
    t = d["audit"]["chain"]
    family = d["contrast"]["O"]
    jitter = d["audit"]["jitter"]["O"]
    s = d["site"]
    return dict(n=o["n"], pairs=o["pairs"], gain=o["new_correct"], seen=e["seen_in_development"],
                ids=e["scene_tracks"], times=e["pair_times"], pairIds=e["camera_tracks"],
                summary=[[o[m+"_"+k] for k in ("correct","wrong","joint")] for m in "PD"],
                factor=[[family[m][k] for k in ("correct","wrong")] for m in ("E2A","E2M")],
                chain=[[t[key][k] for k in ("both","past","moving","C","E","V")] for key in ("road","O")],
                stress=[jitter[k]["correct"] for k in ("standard","lag100","lag300","noise")],
                site=[s["n"],s["hi"],s["narrower"]], invalid=o["W_invalid"])


def bind(render):
    raw = HTML.read_text(encoding="utf8")
    left, rest = raw.split(OPEN)
    _, right = rest.split("</script>",1)
    text = left+OPEN+json.dumps(payload(), separators=(",",":"))+"</script>"+right
    if render:
        HTML.write_text(text, encoding="utf8", newline="\n")
    if HTML.read_bytes() != text.encode():
        raise ValueError("Aggregate mismatch")


def preview():
    opt = os.environ.get("AB_WORK")
    p = (Path(opt) if opt else Path(os.environ["LOCALAPPDATA"])/"ParkingAssignmentBounds20261217")
    p = (p/"preview").resolve()
    if any((q/".git").exists() for q in [p,*p.parents]):
        raise ValueError("Keep private previews outside every repository")
    p.mkdir(exist_ok=True,parents=True)
    return p


def ui(render):
    from playwright.sync_api import sync_playwright
    dest = preview()
    errors, n = [], 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(offline=True, device_scale_factor=1)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: None if r.url == HTML.as_uri() else errors.append("External request"))
        page.set_default_timeout(4000)
        page.goto(HTML.as_uri())
        page.evaluate("document.fonts.ready")
        for w,h in SIZES:
            page.set_viewport_size({"width":w,"height":h})
            for i,j in sorted(set((i,j) for i,j,_ in STATES)):
                page.locator(f'[data-scene="{i}"]').click()
                if j:
                    page.locator(f'[data-choice="{j}"]').click()
                assert page.evaluate("[scene,step]") == [i,j]
                page.evaluate("window.scrollTo(0,0)")
                width,height,bad,wrong = page.evaluate("""()=>{
                  let doc=document.documentElement;
                  let bad=[...document.querySelectorAll("button,h1,h2,.num,.panel,.line,main,footer,nav,.tiny")]
                          .filter(x=>x.scrollWidth>x.clientWidth+2).map(x=>x.className||x.tagName);
                  return [doc.scrollWidth,doc.scrollHeight,bad,/undefined|NaN|Infinity/.test(document.body.innerText)];
                }""")
                if bad or wrong or width>w or w>=1280 and height>h+1:
                    errors.append([w,h,i,j,width,height,bad,wrong])
                n += 1
                if w == 1600:
                    page.screenshot(path=dest/f"scene{i}_{j}.png")
                if w == 360:
                    page.screenshot(path=dest/f"mobile{i}_{j}.png", full_page=True)
            page.keyboard.press("ArrowRight")
            assert page.evaluate("scene") == 0
            page.keyboard.press("ArrowLeft")
            assert page.evaluate("scene") == 5
            page.locator("#next").click()
            assert page.evaluate("scene") == 0
            page.locator("#prev").click()
            assert page.evaluate("scene") == 5
        browser.close()
    if errors:
        raise ValueError(errors[:12])
    print("Offline states", n, "wrap navigation OK")
    if render:
        POSTER.write_bytes((dest/"scene0_0.png").read_bytes())
        frames = [(dest/f"scene{i}_{j}.png").read_bytes() for i,j,k in STATES for _ in range(k)]
        cmd = ["ffmpeg","-y","-nostdin","-v","error","-f","image2pipe","-framerate","1",
               "-vcodec","png","-i","pipe:0","-map_metadata","-1","-an","-vf",f"fps={FPS}",
               "-c:v","libx264","-threads","4","-preset","medium","-crf","14","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(VIDEO)]
        subprocess.run(cmd, input=b"".join(frames), check=True)


def check():
    command = ["ffprobe","-v","error","-show_streams","-of","json",str(VIDEO)]
    stream, = json.loads(subprocess.check_output(command))["streams"]
    assert [stream[k] for k in ("width","height","codec_name","pix_fmt","avg_frame_rate")] == [
        *SIZES[0],"h264","yuv420p",str(FPS)+"/1"]
    assert int(stream["nb_frames"]) == FPS * TOTAL and float(stream["duration"]) == TOTAL
    raw = subprocess.check_output(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(VIDEO),
                                   "-vf","fps=1,scale=320:180,format=gray","-f","rawvideo","-"])
    size = 320*180
    assert len(raw) == TOTAL*size
    t, previous = 0, None
    for page,step,duration in STATES:
        mid = t + duration//2
        current = raw[mid*size:(mid+1)*size]
        assert max(current)-min(current)>120 and current != previous
        if previous is not None:
            assert sum(abs(x-y)>12 for x,y in zip(current,previous))>40
        t, previous = t+duration, current
    print("AB01", TOTAL, "seconds,", TOTAL*FPS, "frames,", len(STATES), "states decoded",
          sha256(VIDEO.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--render",action="store_true")
    p.add_argument("--ui",action="store_true")
    args = p.parse_args()
    bind(args.render)
    if args.render or args.ui:
        ui(args.render)
    check()
