"""Verify the running test UI; encode only sanitized Chromium output for publication."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
from time import sleep
from urllib.request import urlopen

from websocket import create_connection
from browser84 import DevTools

from field import save


def run(a):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    chrome=subprocess.Popen([str(a.chrome),"--headless=new","--disable-background-networking","--disable-gpu",
          "--remote-allow-origins=*",f"--remote-debugging-port={port}",f"--user-data-dir={a.root/'devtools'}","about:blank"],
          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(75):
            try:
                with urlopen(f"http://localhost:{port}/json/list",timeout=3) as response:
                    page=next(x for x in json.load(response) if x["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.1)
        else:
            raise RuntimeError("Chrome did not start")
        websocket=create_connection(page["webSocketDebuggerUrl"],timeout=30)
        try:
            view=DevTools(websocket)
            view.command("Page.enable")
            view.command("Emulation.setDeviceMetricsOverride",width=1420,height=850,deviceScaleFactor=1,mobile=False)
            def open_file(path):
                view.command("Page.navigate",url=path.resolve().as_uri())
                for _ in range(70):
                    if view.expression("document.documentElement.dataset.rendered==='yes'"):
                        return
                    sleep(.1)
                raise RuntimeError("UI did not render")
            open_file(a.public/"test-ui.html")
            state=view.expression("""(()=>{
              jump(2460);const final=Array.from(document.querySelectorAll('#stats b')).map(x=>+x.textContent);
              const inp=document.querySelector('#seed');inp.value=21;document.querySelector('#init').click();
              const altered=+document.querySelectorAll('#stats b')[3].textContent;
              inp.value=18;document.querySelector('#init').click();
              return {stat_last:final,manual_seed_updates_count:altered===21,public_video_elements:document.querySelectorAll('video').length};
            })()""")
            if state["public_video_elements"] or not state["manual_seed_updates_count"] or state["stat_last"]!=[18,0,0,18,19,-1]:
                raise ValueError(state)
            view.expression("jump(2460)")
            view.image(a.public/"test-ui-screen.png")
            frames=a.root/"browser-frames"
            frames.mkdir(exist_ok=True)
            stops=view.expression("""[0,100,260,...D.events.slice(0,8).flatMap(e=>[Math.max(0,e[0]-20),e[0]+1]),2460]""")
            for j,i in enumerate(sorted(stops)):
                view.expression(f"jump({i})")
                view.image(frames/f"frame-{j:03}.png")
            open_file(a.root/"viewer"/"index.html")
            local=view.expression("""(async()=>{
              const videos=[...document.querySelectorAll('video')];
              await Promise.all(videos.map(v=>new Promise((resolve,reject)=>{
                if(v.readyState>=1)return resolve();
                v.addEventListener('loadedmetadata',resolve,{once:true});
                setTimeout(()=>reject('Video metadata unavailable'),10000);
              })));
              const target=240;
              jump(target);
              await Promise.all(videos.map(v=>new Promise((resolve,reject)=>{
                if(!v.seeking&&Math.abs(v.currentTime-target/2)<.01)return resolve();
                v.addEventListener('seeked',resolve,{once:true});
                setTimeout(()=>reject('Video seek unavailable'),10000);
              })));
              return {shared_monitor_seconds:videos.map(v=>v.currentTime),local_video_elements:videos.length};
            })()""")
            if local["local_video_elements"]!=3 or local["shared_monitor_seconds"]!=[120,120,120]:
                raise ValueError(local)
            view.image(a.root/"viewer"/"test-ui-local.png")
            state.update(local)
            state["public_demo_rendered_states"]=len(stops)
            state["public_demo_audio"]=False
        finally:
            websocket.close()
    finally:
        chrome.terminate()
        chrome.wait(timeout=12)
    subprocess.run(["ffmpeg","-nostdin","-y","-v","error","-framerate","1","-i",str(frames/"frame-%03d.png"),
         "-vf","fps=12","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(a.public/"test-ui-demo.mp4")],check=True)
    save(a.root/"browser-verification.json",state)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","public","chrome"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
