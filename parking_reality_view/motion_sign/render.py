"""Render and inspect only the offline HTML. The chart data are aggregate observations."""
import argparse, json, os, subprocess, sys
from pathlib import Path
from sources import REPORT, write, store
from show import html

SIZES=[(1600,900),(1280,720),(1050,780),(768,1024),(390,844),(320,660)]
STORY=[(0,0,10),(0,1,10),(0,2,10),
       (1,0,8),(1,1,6),(1,2,6),(2,0,8),(2,1,7),(2,2,7),
       (3,0,7),(3,1,8),(3,2,8),(4,0,7),(4,1,9),(4,2,7),(5,0,9),(5,1,8)]
SEC=sum(v[2] for v in STORY)


def check(t,msg):
    if not t:
        raise ValueError(msg)


def inspect(file,folder,animate=False,quick=False):
    from playwright.sync_api import sync_playwright
    folder.mkdir(parents=True,exist_ok=True)
    faults=[]
    n=0
    with sync_playwright() as app:
        browser=app.chromium.launch(channel="msedge",headless=True,args=[
          "--disable-background-networking","--disable-sync","--disable-gpu","--no-first-run"])
        page=browser.new_page(offline=True,service_workers="block",locale="ko-KR",reduced_motion="reduce")
        page.set_default_timeout(6000)
        page.on("pageerror",lambda e:faults.append(str(e)))
        page.on("request",lambda req:faults.append("network") if req.url!=file.as_uri() else None)
        page.goto(file.as_uri())
        page.evaluate("document.fonts.ready")
        check(page.evaluate("steps")==[[i,j] for i,j,_ in STORY],"unrecorded option")
        for w,h in SIZES:
            page.set_viewport_size(dict(width=w,height=h))
            for i,j,_ in STORY:
                if j==0:
                    page.locator(f'[data-page="{i}"]').click()
                page.locator(f'[data-option="{j}"]').click()
                page.evaluate("scrollTo(0,0)")
                result=page.evaluate("""()=>{
                  let d=document.documentElement;
                  let cells=[...document.querySelectorAll('button,h1,h2,#body,#stat,.bar,aside,.options,#plot,#visual,.foot,.count')];
                  let bad=cells.filter(b=>b.scrollWidth>b.clientWidth+2||b.scrollHeight>b.clientHeight+2);
                  return [page,option,d.scrollWidth,d.scrollHeight,
                    bad.map(b=>[b.id||b.className||b.tagName,b.clientHeight,b.scrollHeight,b.clientWidth,b.scrollWidth]),
                    document.querySelectorAll('[aria-pressed=true]').length,
                    document.querySelectorAll('[aria-current=page]').length,
                    el('title').textContent===study[page].options[option].title,
                    !/null|undefined|NaN|Infinity|@@/.test(document.body.innerText)]
                }""")
                if (result[:2]!=[i,j] or result[2]>w+1 or (w>=1280 and result[3]>h+1)
                    or result[4:]!=[[],1,1,True,True]):
                    faults.append([w,h,i,j,result])
                n+=1
                if (w in [390,1600] and (not quick or (i,j) in [(0,0),(0,2),(1,0),(3,1),(4,1),(5,0)])):
                    page.screenshot(path=folder/f"{w}-{i}-{j}.png",full_page=True)
            page.locator("#next").click()
            check(page.evaluate("[page,option]")==[0,0],"wrap")
            page.locator("#scrub").focus()
            page.keyboard.press("ArrowLeft")
            check(page.evaluate("[page,option,+el('scrub').value]")==[0,0,79],"keyboard slider")
            page.locator("#prev").focus()
            page.keyboard.press("ArrowLeft")
            check(page.evaluate("[page,option]")==[5,1],"navigation")
            page.keyboard.press("ArrowRight")
            page.locator("#play").click()
            check(page.evaluate("()=>new Promise(resolve=>setTimeout(()=>resolve(+el('scrub').value>80),550))"),"playback")
            page.evaluate("stop()")
        if not faults and animate:
            page.set_viewport_size(dict(width=1600,height=900))
            for j in range(3):
                page.evaluate("j=>show(0,j)",j)
                for k in range(96):
                    page.evaluate("k=>move(k)",k)
                    page.screenshot(path=folder/f"anim-{j}-{k}.png")
        browser.close()
    if faults:
        raise ValueError((len(faults),faults[:6]))
    print("viewport checks",n,"OK",flush=True)
    return dict(dimensions=SIZES,states=n,choices=len(STORY),network=0,errors=0,
                slider=True,keyboard=True,play=True)


def encode(folder):
    vid=REPORT/"MS01.mp4"
    (REPORT/"MS01.png").write_bytes((folder/"1600-0-0.png").read_bytes())
    cmd=["ffmpeg","-nostdin","-y","-loglevel","error","-f","image2pipe","-framerate","10",
         "-vcodec","png","-i","pipe:0","-vf","fps=30","-an","-map_metadata","-1",
         "-c:v","libx264","-threads","4","-preset","fast","-crf","15","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(vid)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,j,seconds in STORY:
            frame=(folder/f"1600-{i}-{j}.png").read_bytes()
            for k in range(seconds*10):
                if i==0:
                    frame=(folder/f"anim-{j}-{min(k,95)}.png").read_bytes()
                proc.stdin.write(frame)
        proc.stdin.close()
        check(proc.wait()==0,"encode")


def verify_video(file):
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(file)]))
    check(len(info["streams"])==1,"one silent stream")
    v=info["streams"][0]
    check([v["codec_name"],v["width"],v["height"],v["r_frame_rate"],v["pix_fmt"]]
          ==["h264",1600,900,"30/1","yuv420p"],"format")
    check(int(v["nb_frames"])==SEC*30 and abs(float(v["duration"])-SEC)<.001,"length")
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-xerror","-i",str(file),
                    "-map","0:v:0","-f","null","-"],check=True)
    print("full decode",SEC,"s",SEC*30,"frames",flush=True)
    return dict(width=1600,height=900,seconds=SEC,frames=SEC*30,fps=30,codec="h264",audio=False,decoded=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["render","check","decode"])
    arg=ap.parse_args()
    path=REPORT/"index.html"
    video=REPORT/"MS01.mp4"
    if arg.action=="decode":
        verify_video(video)
    else:
        make=arg.action=="render"
        if make:
            path.write_text(html(),encoding="utf-8",newline="\n")
        check(path.read_text(encoding="utf-8")==html(),"HTML source")
        folder=store()/"screen"
        meta=inspect(path,folder,make)
        if make:
            encode(folder)
        meta["video"]=verify_video(video)
        if make:
            write(REPORT/"screen.json",meta)
        else:
            check(json.loads(json.dumps(meta))==json.loads((REPORT/"screen.json").read_bytes()),"metadata")
