"""Run actual Chromium and publish only the aggregate-only screen recording."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
from time import sleep
from urllib.request import urlopen

from browser84 import DevTools
from websocket import create_connection

from field import save


def verify(a):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    proc=subprocess.Popen([str(a.chrome),"--headless=new","--disable-gpu","--disable-background-networking",
        "--remote-allow-origins=*",f"--remote-debugging-port={port}",f"--user-data-dir={a.root/'chrome'}","about:blank"],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(75):
            try:
                with urlopen(f"http://127.0.0.1:{port}/json/list",timeout=3) as req:
                    page=next(q for q in json.load(req) if q["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.1)
        else:
            raise RuntimeError("Chrome not reachable")
        ws=create_connection(page["webSocketDebuggerUrl"],timeout=30)
        try:
            browser=DevTools(ws)
            browser.command("Page.enable")
            browser.command("Emulation.setDeviceMetricsOverride",width=1440,height=850,deviceScaleFactor=1,mobile=False)
            def page_load(path):
                browser.command("Page.navigate",url=path.resolve().as_uri())
                for _ in range(75):
                    if browser.expression("document.documentElement.dataset.rendered==='yes'"):
                        return
                    sleep(.12)
                raise RuntimeError("Viewer did not render")
            page_load(a.public/"review-ui.html")
            raw=browser.expression("""(()=>{
                   jump(1000);
                   const before=document.querySelector('#chart').toDataURL(),method=document.querySelector('#method');
                   method.value='0'; method.onchange();
                   const changed=before!==document.querySelector('#chart').toDataURL();
                   method.value='3';method.onchange();
                   return {public_video_elements:document.querySelectorAll('video').length,method_changes_chart:changed};
                 })()""")
            if raw["public_video_elements"] or not raw["method_changes_chart"]:
                raise ValueError(raw)
            browser.image(a.public/"execution-screen.png")
            seq=a.root/"ui-demo-frames"
            seq.mkdir(exist_ok=True)
            stops=browser.expression("D.review.filter(r=>r[3]).map(r=>r[0]).concat([0,2460]).sort((a,b)=>a-b)")
            for k,t in enumerate(stops):
                browser.expression(f"jump({t})")
                browser.image(seq/f"frame-{k:03}.png")
            page_load(a.root/"viewer"/"index.html")
            details=browser.expression("""(async()=>{
              const v=Array.from(document.querySelectorAll('video'));
              await Promise.all(v.map(x=>new Promise((resolve,reject)=>{
                if(x.readyState>=1)return resolve(); x.addEventListener('loadedmetadata',resolve,{once:true});
                setTimeout(()=>reject('metadata'),10000);
              })));
              const selector=document.querySelector('#review');selector.selectedIndex=1;selector.onchange();
              const desired=Number(selector.value)/2;
              await Promise.all(v.map(x=>new Promise((resolve,reject)=>{
                if(!x.seeking&&Math.abs(x.currentTime-desired)<.02)return resolve();
                x.addEventListener('seeked',resolve,{once:true});setTimeout(()=>reject('seek'),10000);
              })));
              return {review_intervals:selector.options.length-1,local_video_elements:v.length,seek_verified:v.every(x=>Math.abs(x.currentTime-desired)<.02)};
            })()""")
            if details!={"review_intervals":14,"local_video_elements":3,"seek_verified":True}:
                raise ValueError(details)
            browser.image(a.root/"viewer"/"local-execution.png")
            raw.update(details)
            raw["public_rendered_states"]=len(stops)
        finally:
            ws.close()
    finally:
        proc.terminate()
        proc.wait(timeout=12)
    outfile=a.public/"review-demo.mp4"
    subprocess.run(["ffmpeg","-nostdin","-y","-v","error","-framerate","1","-i",str(seq/"frame-%03d.png"),
       "-vf","fps=12","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(outfile)],check=True)
    streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,duration","-of","json",str(outfile)]))["streams"]
    if len(streams)!=1 or streams[0]["codec_type"]!="video":
        raise ValueError("Public demo media scope")
    raw["demo_media"]=streams[0]
    metrics=json.loads((a.public/"metrics.json").read_bytes())
    metrics["browser_verification"]=raw
    save(a.public/"metrics.json",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","public","chrome"):
        p.add_argument(k,type=Path)
    verify(p.parse_args())
