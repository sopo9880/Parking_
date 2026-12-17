"""Verify CE01 data bindings and render the offline, public-only explainer."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from check_bundle import REPORT, arithmetic

HTML = REPORT/"index.html"
POSTER = REPORT/"CE01.png"
VIDEO = REPORT/"CE01.mp4"
DIMS = [(1600,900),(1280,720),(1024,768),(768,1024),(390,844),(360,800)]
ORDER = [(0,0,5),(0,1,4),(1,0,3),(1,1,3),(1,2,4),(2,0,6),(2,1,3),(2,2,3),
         (3,0,7),(4,0,7),(5,0,7),(6,0,8)]
TOTAL = sum(t for _,_,t in ORDER)
START = '<script type="application/json" id="stats">'
FPS = 24


def data():
    stats = json.loads((REPORT/"metrics.json").read_bytes())
    arithmetic(stats)
    evidence = stats["data"]
    pub = evidence["public"]
    m = pub["methods"]
    t,x = m["T"]["all"],m["X"]["all"]
    joint = evidence["audit"]["strict_joint"]
    cells = [evidence["diagnostic"][k]["rates"]["5"] for k in ("23","12","13")]
    new = m["X"]["additional"]
    a = evidence["audit"]["counterfactual"]
    e = pub["events"]
    assert sum(pub["gates"]["checks"].values())==5
    payload = dict(joint=[t["joint"],x["joint"],joint["T"]["strict_joint"],joint["X"]["strict_joint"]],
                   field=[[v["raw"],v["peak_followup"],v["gap"]] for v in cells],
                   links=[new[k] for k in ("same","different","unknown")],
                   boxes=[e[r][c] for r in ("different","different_same_minute") for c in ("both","n")],
                   debits=[a[k] for k in ("known","wrong","unknown")],
                   errors=[f"{q[k]:.3f}" for k in ("mae","mapped_mae") for q in (t,x)],
                   table=[[format(m[k]["all"]["mae"],".3f"),m[k]["links"]["different"],m[k]["all"]["joint"]]
                          for k in ("T","X","N","G")])
    return json.dumps(payload,separators=(",",":"),allow_nan=False)


def bind(write):
    html = HTML.read_text(encoding="utf8")
    left, tail = html.split(START)
    _, right = tail.split("</script>",1)
    correct = left+START+data()+"</script>"+right
    if write:
        HTML.write_text(correct,encoding="utf8",newline="\n")
    if HTML.read_bytes()!=correct.encode():
        raise ValueError("Presentation data do not match the audited summaries")


def dest():
    folder = Path(os.getenv("CE_WORK",Path(os.environ["LOCALAPPDATA"])/
                            "ParkingCrossViewEvidence20261217")).resolve()/"preview"
    if any((p/".git").exists() for p in (folder,*folder.parents)):
        raise ValueError("Write previews in private scratch")
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def ui(render):
    from playwright.sync_api import sync_playwright
    folder = dest()
    errors = []
    states = 0
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(offline=True,device_scale_factor=1,reduced_motion="reduce")
        page.set_default_timeout(5000)
        page.on("pageerror",lambda ex:errors.append(str(ex)))
        page.on("request",lambda r:None if r.url.startswith("file:") else errors.append("Unexpected request"))
        page.goto(HTML.as_uri())
        page.evaluate("document.fonts.ready")
        for w,h in DIMS:
            page.set_viewport_size(dict(width=w,height=h))
            for i,j,_ in ORDER:
                page.locator(f'[data-page="{i}"]').click()
                if j:
                    page.locator(f'[data-step="{j}"]').click()
                assert page.evaluate("[pageNo,state]")==[i,j]
                page.evaluate("window.scrollTo(0,0)")
                w1,h1,breach,bad = page.evaluate("""() => {
                  let r=document.documentElement;
                  let nodes=[...document.querySelectorAll("h1,h2,.card,.num,.mid,.bar,button,.trend,.small,td,th")];
                  let failed=nodes.filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>e.className||e.tagName);
                  return [r.scrollWidth,r.scrollHeight,failed,/undefined|NaN|Infinity/.test(document.body.innerText)]
                }""")
                if w1>w+1 or w>=1280 and h1>h+1 or breach or bad:
                    errors.append((w,h,i,j,w1,h1,breach,bad))
                states += 1
                if w==1600:
                    page.screenshot(path=folder/f"p{i}_{j}.png")
                if w==390 and j==0:
                    page.screenshot(path=folder/f"small{i}.png",full_page=True)
            page.keyboard.press("ArrowRight")
            assert page.evaluate("pageNo")==0
            page.keyboard.press("ArrowLeft")
            assert page.evaluate("pageNo")==6
        browser.close()
    if errors:
        raise ValueError(errors[:12])
    print("CE01:",states,"offline viewport states, alphabetic and numeric labels, arrows OK")
    if render:
        POSTER.write_bytes((folder/"p0_0.png").read_bytes())
        video(folder)


def video(folder):
    """Actual UI snapshots; raw camera inputs are neither present nor accepted."""
    files = [(folder/f"p{i}_{j}.png").read_bytes() for i,j,n in ORDER for _ in range(n)]
    cmd = ["ffmpeg","-nostdin","-y","-v","error","-f","image2pipe","-framerate","1",
           "-vcodec","png","-i","pipe:0","-map_metadata","-1","-an","-vf",f"fps={FPS}",
           "-frames:v",str(TOTAL*FPS),"-c:v","libx264","-threads","4","-preset","medium",
           "-crf","14","-pix_fmt","yuv420p","-movflags","+faststart",str(VIDEO)]
    subprocess.run(cmd,input=b"".join(files),check=True)


def verify():
    stream,=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",
                                                str(VIDEO)]))["streams"]
    assert (stream["width"],stream["height"])==DIMS[0] and stream["codec_name"]=="h264"
    assert stream["pix_fmt"]=="yuv420p" and stream["avg_frame_rate"]==f"{FPS}/1"
    assert int(stream["nb_frames"])==TOTAL*FPS and float(stream["duration"])==TOTAL
    raw=subprocess.check_output(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(VIDEO),
                                 "-vf","fps=1,scale=240:135,format=gray","-f","rawvideo","-"])
    size=240*135
    assert len(raw)==size*TOTAL
    marks, t = set(),0
    for i,j,n in ORDER:
        marks.add(raw[(t+1)*size:(t+2)*size])
        t+=n
    assert len(marks)==len(ORDER)
    print("CE01:", TOTAL,"seconds,",TOTAL*FPS,"frames decoded,",len(marks),"distinct states")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--render",action="store_true")
    parser.add_argument("--ui",action="store_true")
    parser.add_argument("--bind",action="store_true")
    args=parser.parse_args()
    bind(args.render or args.bind)
    if args.render or args.ui:
        ui(args.render)
    if args.render or not (args.bind or args.ui):
        verify()
