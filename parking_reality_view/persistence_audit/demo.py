"""Render only the synthetic PA01 explainer, with no CCTV, image rows or network."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
OUT = HERE.parent/"reports"/"persistence-audit"
HTML, VIDEO = OUT/"index.html", OUT/"PA01.mp4"
SIZES = [(1600,900),(1280,720),(1024,768),(768,1024),(390,844),(360,800)]
SCENES, SEC, FPS = 6, 10, 24


def html():
    data = json.loads((OUT/"metrics.json").read_bytes())
    from pa_sim import EXPECTED
    from check_bundle import arithmetic
    arithmetic(data)
    data["sim"] = EXPECTED
    stats = json.dumps(data,separators=(",",":"),allow_nan=False)
    assert "<" not in stats and "://" not in stats
    return (HERE/"report_view.html").read_text(encoding="utf8").replace("__PA_METRICS__",stats)


def ui(publish, target):
    from playwright.sync_api import sync_playwright
    checks, problems = 0, []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge",headless=True)
        page = browser.new_page(offline=True,device_scale_factor=1,reduced_motion="reduce")
        page.on("pageerror",lambda exc:problems.append(str(exc)))
        page.on("request",lambda req:None if req.url.startswith("file:") else problems.append("network"))
        page.set_default_timeout(6000)
        page.goto(HTML.as_uri())
        page.evaluate("document.fonts.ready")
        for w,h in SIZES:
            page.set_viewport_size(dict(width=w,height=h))
            for i in range(SCENES):
                page.locator(f"[data-page='{i}']").click()
                if i == 1:
                    for j in range(4):
                        page.locator(f"[data-stage='{j}']").click()
                        assert page.evaluate("phase")==j
                        if publish and (w,h)==SIZES[0]:
                            page.screenshot(path=target/f"trial{j}.png")
                    page.locator("[data-stage='0']").click()
                assert page.evaluate("screenNo")==i
                size = page.evaluate("""() => {
                    const root=document.documentElement;
                    const errors=[...document.querySelectorAll("h1,h2,p,td,th,button,.tile,.dark,.row,.num,.tag,.step")]
                    .filter(n=>n.clientWidth && n.scrollWidth>n.clientWidth+2)
                    .map(n=>[n.className || n.tagName,n.scrollWidth-n.clientWidth]);
                    return [root.scrollWidth,root.scrollHeight,errors,
                        /undefined|NaN|Infinity/.test(document.body.innerText)];}""")
                if size[0]>w+1 or (w>=1280 and size[1]>h+1) or size[2] or size[3]:
                    problems.append((w,h,i,size))
                checks+=1
                if publish and (w,h)==SIZES[0]:
                    page.screenshot(path=target/f"scene{i}.png")
                if publish and (w,h)==(390,844):
                    page.screenshot(path=target/f"mobile{i}.png",full_page=True)
            page.keyboard.press("ArrowRight")
            assert page.evaluate("screenNo")==0
            page.keyboard.press("ArrowLeft")
            assert page.evaluate("screenNo")==SCENES-1
            page.locator("#next").click()
            assert page.evaluate("screenNo")==0
            page.locator("#prev").click()
            assert page.evaluate("screenNo")==SCENES-1
        browser.close()
    print("Offline screens:",checks,"issues:",problems[:10],flush=True)
    assert checks==len(SIZES)*SCENES and not problems
    if publish:
        (OUT/"PA01.png").write_bytes((target/"scene0.png").read_bytes())



def movie(folder):
    # Record the actual slides and four clickable intervention states. 2.5 s per state.
    files = [folder/(f"trial{j}.png" if i==1 else f"scene{i}.png") for i in range(SCENES) for j in range(4)]
    cmd = ["ffmpeg","-nostdin","-y","-v","error","-f","image2pipe","-framerate","2/5","-vcodec","png",
           "-i","pipe:0","-map_metadata","-1","-an","-vf",f"fps={FPS}","-frames:v",str(FPS*SEC*SCENES),
           "-c:v","libx264","-threads","4","-preset","medium","-crf","14","-pix_fmt","yuv420p",
           "-movflags","+faststart",str(VIDEO)]
    subprocess.run(cmd,input=b"".join(f.read_bytes() for f in files),check=True)


def verify():
    assert HTML.read_bytes()==html().encode()
    s,=json.loads(subprocess.check_output(["ffprobe","-v","error","-print_format","json",
                                           "-show_streams",str(VIDEO)]))["streams"]
    assert s["codec_name"]=="h264" and s["pix_fmt"]=="yuv420p"
    assert (s["width"],s["height"])==SIZES[0] and s["avg_frame_rate"]==f"{FPS}/1"
    assert float(s["duration"])==SCENES*SEC and int(s["nb_frames"])==FPS*SEC*SCENES
    subprocess.run(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(VIDEO),"-f","null","-"],check=True)
    samples=subprocess.check_output(["ffmpeg","-v","error","-i",str(VIDEO),"-vf",
          "fps=2/5,scale=320:180,format=gray","-f","rawvideo","-"])
    stride=320*180
    assert len(samples)==SCENES*4*stride
    parts=[samples[i:i+stride] for i in range(0,len(samples),stride)]
    assert len(set(parts[4:8]))==4 and len({parts[j*4] for j in range(SCENES)})==SCENES
    print("PA01 H.264: 1600x900, 60 s, 1440 frames decoded; 6 slides and 4 interventions verified")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--render",action="store_true")
    cli.add_argument("--check-ui",action="store_true")
    args=cli.parse_args()
    if args.render:
        HTML.write_text(html(),encoding="utf8",newline="\n")
    if args.render or args.check_ui:
        folder=Path(os.getenv("PA_WORK",Path(os.environ.get("LOCALAPPDATA",tempfile.gettempdir()))/
                              "ParkingPersistenceAudit20261217")).resolve()/"preview"
        if any((p/".git").exists() for p in [folder,*folder.parents]):
            raise RuntimeError("Preview must be kept outside a checkout")
        folder.mkdir(parents=True,exist_ok=True)
        ui(args.render,folder)
        if args.render:
            movie(folder)
    verify()
