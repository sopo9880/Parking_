"""Verify public rendering and blind review controls in local Chrome."""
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
from seal import read


def run(a):
    blind=a.root/"blind"/"index.html"
    payload=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',blind.read_text(encoding="utf-8"),re.S)[1])
    if len(payload["cases"])!=37 or any(set(q)!={"id","start"} for q in payload["cases"]):
        raise ValueError("Blind payload reveals more than locator metadata")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    launcher=subprocess.Popen([str(a.chrome),"--headless=new","--disable-background-networking","--disable-gpu",
        f"--remote-debugging-port={port}","--remote-allow-origins=*",
        f"--user-data-dir={a.root/'chrome-observability'}","about:blank"],stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(70):
            try:
                with urlopen(f"http://127.0.0.1:{port}/json/list",timeout=3) as response:
                    page=next(p for p in json.load(response) if p["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.1)
        else:
            raise RuntimeError("Chromium debugging endpoint did not start")
        ws=create_connection(page["webSocketDebuggerUrl"],timeout=25)
        try:
            dev=DevTools(ws)
            dev.command("Page.enable")
            dev.command("Emulation.setDeviceMetricsOverride",width=1440,height=820,deviceScaleFactor=1,mobile=False)
            def navigate(path):
                dev.command("Page.navigate",url=path.resolve().as_uri())
                for _ in range(70):
                    if dev.expression("document.documentElement.dataset.rendered==='yes'"):
                        return
                    sleep(.12)
                raise RuntimeError(f"UI did not load: {path.name}")
            navigate(a.public/"analysis-viewer.html")
            case_count=dev.expression("document.querySelector('#cases').options.length")
            if case_count!=14 or dev.expression("document.querySelectorAll('video').length")!=0:
                raise ValueError("Invalid public viewer")
            dev.image(a.public/"execution-screen.png")
            frames=a.root/"demo-frames"
            frames.mkdir(exist_ok=True)
            for i in range(case_count):
                dev.expression(f"showCase({i})")
                dev.image(frames/f"frame-{i:03}.png")
            navigate(blind)
            result=dev.expression("""(async()=>{
              const decks=[...document.querySelectorAll('video')];
              await Promise.all(decks.map(v=>new Promise((resolve,reject)=>{
                if(v.readyState>=1)return resolve();
                v.addEventListener('loadedmetadata',resolve,{once:true});
                setTimeout(()=>reject('metadata'),10000);
              })));
              const menu=document.querySelector('#cases');menu.selectedIndex=2;menu.onchange();
              const target=D.cases[2].start;
              await Promise.all(decks.map(v=>new Promise((resolve,reject)=>{
                if(!v.seeking&&Math.abs(v.currentTime-target)<.02)return resolve();
                v.addEventListener('seeked',resolve,{once:true});setTimeout(()=>reject('seek'),10000);
              })));
              const response=document.querySelector('#result');response.value='unknown';document.querySelector('#save').click();
              return {blind_case_count:menu.options.length,local_videos:decks.length,
                 video_seek_Same_monitor_clock:decks.every(v=>Math.abs(v.currentTime-target)<.02),
                 transient_test_vote_saved:document.querySelector('#status').value==='1 / 37'};
            })()""")
            if result!={"blind_case_count":37,"local_videos":3,"video_seek_Same_monitor_clock":True,"transient_test_vote_saved":True}:
                raise ValueError(result)
            result["person_reviews_completed"]=0
            result["public_cases"]=case_count
            result["public_raw_video_elements"]=0
            result["blind_payload_has_only_case_locator"]=True
        finally:
            ws.close()
    finally:
        launcher.terminate()
        launcher.wait(timeout=12)
    movie=a.public/"visual-diagnostic-demo.mp4"
    subprocess.run(["ffmpeg","-nostdin","-y","-v","error","-framerate","1","-i",str(frames/"frame-%03d.png"),
        "-vf","fps=12","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)],check=True)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,duration",
          "-of","json",str(movie)]))["streams"]
    if len(info)!=1 or info[0]["codec_type"]!="video":
        raise ValueError("Unexpected type in public demo")
    p=a.public/"metrics.json"
    m=read(p)
    m["browser_verification"]=result|{"demo_video":info[0]}
    save(p,m)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","public","chrome"):
        parser.add_argument(k,type=Path)
    run(parser.parse_args())
