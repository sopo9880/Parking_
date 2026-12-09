"""Check the local blind tool and capture an aggregate-only browser demonstration."""
import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
from time import sleep
from urllib.request import urlopen

from browser84 import DevTools
from websocket import create_connection

from field import save
from replay import read


def execute(a):
    private=a.root/"viewer"
    text=(private/"blind.html").read_text(encoding="utf-8")
    payload=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',text,re.S)[1])
    if len(payload["cases"])!=55 or any(set(r)!={"id","start"} for r in payload["cases"]):
        raise ValueError("Blind payload contains extra metadata")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    proc=subprocess.Popen([str(a.chrome),"--headless=new","--disable-background-networking","--disable-gpu",
            "--remote-allow-origins=*",f"--remote-debugging-port={port}",f"--user-data-dir={a.root/'chrome-event'}","about:blank"],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(70):
            try:
                with urlopen(f"http://127.0.0.1:{port}/json/list",timeout=3) as r:
                    page=next(x for x in json.load(r) if x["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.1)
        else:
            raise RuntimeError("Chromium endpoint unavailable")
        ws=create_connection(page["webSocketDebuggerUrl"],timeout=25)
        try:
            b=DevTools(ws)
            b.command("Page.enable")
            b.command("Emulation.setDeviceMetricsOverride",width=1440,height=900,deviceScaleFactor=1,mobile=False)
            def open_page(path):
                b.command("Page.navigate",url=path.resolve().as_uri())
                for _ in range(70):
                    if b.expression("document.documentElement.dataset.rendered==='yes'"):
                        return
                    sleep(.12)
                raise RuntimeError(f"UI not ready: {path.name}")
            open_page(a.public/"test-ui.html")
            if b.expression("document.querySelectorAll('video').length")!=0:
                raise ValueError("Public page includes raw CCTV")
            b.image(a.public/"execution-screen.png")
            frames=a.root/"public-ui-frames"
            frames.mkdir(exist_ok=True)
            for i in range(9):
                b.expression(f"selectCase({i})")
                b.image(frames/f"frame-{i:03}.png")
            open_page(private/"blind.html")
            result=b.expression("""(async()=>{
              const vids=[...document.querySelectorAll('video')];
              await Promise.all(vids.map(v=>new Promise((ok,fail)=>{
                if(v.readyState>=1)return ok();v.addEventListener('loadedmetadata',ok,{once:true});
                setTimeout(()=>fail('metadata'),10000);
              })));
              const selector=document.querySelector('#cases');selector.selectedIndex=2;selector.onchange();
              const expected=D.cases[2].start;
              await Promise.all(vids.map(v=>new Promise((ok,fail)=>{
                if(!v.seeking&&Math.abs(v.currentTime-expected)<.02)return ok();
                v.addEventListener('seeked',ok,{once:true});setTimeout(()=>fail('seek'),10000);
              })));
              document.querySelector('#result').value='unknown';document.querySelector('#save').click();
              return {review_cases:selector.options.length,raw_videos:vids.length,
               same_monitor_seek:vids.every(v=>Math.abs(v.currentTime-expected)<.02),
               temporary_test_vote_saved:document.querySelector('#status').value==='1 / 55'};
            })()""")
            if result!={"review_cases":55,"raw_videos":3,"same_monitor_seek":True,"temporary_test_vote_saved":True}:
                raise ValueError(result)
            result["field_person_labels_available"]=0
            result["public_raw_video_elements"]=0
        finally:
            ws.close()
    finally:
        proc.terminate()
        proc.wait(timeout=12)
    movie=a.public/"event-evidence-demo.mp4"
    subprocess.run(["ffmpeg","-nostdin","-y","-v","error","-framerate","1","-i",str(frames/"frame-%03d.png"),"-vf","fps=12","-an",
        "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)],check=True)
    tester=a.public/"metrics.json"
    m=read(tester)
    m["browser_verification"]=result
    save(tester,m)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","public","chrome"):
        p.add_argument(key,type=Path)
    execute(p.parse_args())
