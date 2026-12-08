"""Exercise local and published views in Chromium and capture their real output."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
from time import sleep
from urllib.request import urlopen

from browser84 import DevTools
from websocket import create_connection


def inspect(chrome, source, screenshot, profile, private):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    process=subprocess.Popen([str(chrome),"--headless=new","--disable-gpu","--disable-background-networking",
        f"--remote-debugging-port={port}","--remote-allow-origins=*",
        f"--user-data-dir={profile}",source.resolve().as_uri()],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(100):
            try:
                with urlopen(f"http://127.0.0.1:{port}/json/list",timeout=2) as http:
                    page=next(p for p in json.load(http) if p["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.10)
        else:
            raise RuntimeError("Chromium debugging endpoint did not start")
        ws=create_connection(page["webSocketDebuggerUrl"],timeout=35)
        try:
            viewer=DevTools(ws)
            viewer.command("Page.enable")
            viewer.command("Emulation.setDeviceMetricsOverride",width=1440,height=(940 if private else 820),deviceScaleFactor=1,mobile=False)
            for _ in range(70):
                if viewer.expression("document.documentElement.dataset.rendered==='yes'"):
                    break
                sleep(.18)
            else:
                raise RuntimeError("Viewer did not draw")
            state=viewer.expression("""(async()=>{
              const videos=Array.from(document.querySelectorAll('video'));
              await Promise.all(videos.map(v=>new Promise((resolve,reject)=>{
                if(v.readyState>=2)return resolve();
                v.addEventListener('loadeddata',resolve,{once:true});
                v.addEventListener('error',reject,{once:true});
                setTimeout(()=>reject('local media loading timed out'),12000);
              })));
              const target=D.candidates[0].frame/2;
              await Promise.all(videos.map(v=>new Promise((resolve,reject)=>{
                if(Math.abs(v.currentTime-target)<.02&&!v.seeking)return resolve();
                v.addEventListener('seeked',resolve,{once:true});v.currentTime=target;
                setTimeout(()=>reject('local media seeking timed out'),10000);
              })));
              const sample=document.querySelector('.space');
              const original=sample.toDataURL();
              document.querySelector('#top').click();
              const changed=original!==sample.toDataURL();
              document.querySelector('#orbit').click();
              return {canvas_count:document.querySelectorAll('.space').length,video_count:videos.length,
                 native_video_positions:videos.map(v=>v.currentTime),time_label:document.querySelector('#clock').value,
                 camera_count:document.querySelectorAll('article').length,top_view_changes_projection:changed,
                 candidate_caption:document.querySelector('#evidence').textContent};
            })()""")
            if state["camera_count"]!=3 or state["video_count"]!=(3 if private else 0) or not state["top_view_changes_projection"]:
                raise ValueError(state)
            viewer.image(screenshot)
            state["redraw"]=viewer.expression("""(async()=>{
             let frames=0,spend=0;const start=performance.now();
             return await new Promise(resolve=>{
               const pass=()=>{const t=performance.now();draw();spend+=performance.now()-t;frames++;
                if(performance.now()-start>=1800)resolve({frames,elapsed_ms:performance.now()-start,mean_draw_ms:spend/frames});
                else requestAnimationFrame(pass);};
               requestAnimationFrame(pass);});
             })()""")
            return state
        finally:
            ws.close()
    finally:
        process.terminate()
        process.wait(timeout=15)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("chrome","root","public"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    result={}
    for name,src,dst,private in (("public",a.public/"reality-view.html",a.public/"viewer-screen.png",False),
        ("local",a.root/"viewer"/"index.html",a.root/"viewer"/"viewer-screen-local.png",True)):
        result[name]=inspect(a.chrome,src,dst,a.root/f"chrome-{name}",private)
    (a.root/"browser.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
