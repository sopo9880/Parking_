"""Capture the real offline Chrome viewer and measure its independent redraw throughput."""
import argparse
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
from time import sleep
import urllib.request

from websocket import create_connection


class DevTools:
    def __init__(self,sock):
        self.socket=sock
        self.serial=0

    def command(self,method,**params):
        self.serial+=1
        serial=self.serial
        self.socket.send(json.dumps({"id":serial,"method":method,"params":params}))
        while True:
            msg=json.loads(self.socket.recv())
            if msg.get("id")==serial:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    def expression(self,js):
        r=self.command("Runtime.evaluate",expression=js,awaitPromise=True,returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    def image(self,path,clip=None):
        params={"format":"png","captureBeyondViewport":False}
        if clip:
            params["clip"]={**clip,"scale":1}
        data=self.command("Page.captureScreenshot",**params)["data"]
        path.write_bytes(base64.b64decode(data))


def launch(root,chrome,path,prefix,old=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    proc=subprocess.Popen([str(chrome),"--headless=new","--disable-background-networking","--disable-gpu",
         f"--remote-debugging-port={port}","--remote-allow-origins=*",
         f"--user-data-dir={root/f'chrome-{prefix}'}","--window-size=1440,1070",path.resolve().as_uri()],
         stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list",timeout=2) as source:
                    pages=json.load(source)
                page=next(x for x in pages if x["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.12)
        else:
            raise RuntimeError("Could not open local browser debug surface")
        websocket=create_connection(page["webSocketDebuggerUrl"],timeout=25)
        try:
            browser=DevTools(websocket)
            browser.command("Page.enable")
            browser.command("Emulation.setDeviceMetricsOverride",width=1440,height=1070,deviceScaleFactor=1,mobile=False)
            for _ in range(70):
                if browser.expression("document.documentElement.dataset.rendered==='yes'"):
                    break
                sleep(.15)
            else:
                raise RuntimeError("Viewer never produced a frame")
            state=browser.expression("""(async () => {
                const cam=document.querySelector('#camera');
                cam.value='bottom_left';cam.onchange();
                const video=document.querySelector('#video');
                await new Promise(resolve=>video.readyState>=1?resolve():video.addEventListener('loadedmetadata',resolve,{once:true}));
                const target=typeof current==='function'?current().demo/2:900;
                await new Promise(resolve=>{video.addEventListener('seeked',resolve,{once:true});video.currentTime=target;});
                draw();
                const clip=document.querySelector('#space').getBoundingClientRect();
                return {clip:{x:Math.floor(clip.left),y:Math.floor(clip.top),width:Math.floor(clip.width),height:Math.floor(clip.height)},time:video.currentTime};
            })()""")
            browser.image(root/f"{prefix}-screen-local.png")
            if not old:
                browser.image(root/f"{prefix}-canvas-public.png",state["clip"])
                browser.expression("""(() => {
                   document.querySelector('#video').style.visibility='hidden';
                   document.querySelector('#overlay').style.visibility='hidden';
                   const box=document.querySelector('.surface'), label=document.createElement('div');
                   label.textContent='현장 CCTV · 로컬 보관';
                   label.style.cssText='position:absolute;inset:0;display:grid;place-items:center;background:#121b26;color:#9eb3c8;font:16px system-ui;';
                   box.appendChild(label); return true;
                })()""")
                browser.image(root/f"{prefix}-screen-public.png")
                state["render_speed"]=browser.expression("""(async () => {
                    let frames=0;const start=performance.now();let cumulative=0;
                    return await new Promise(resolve=>{
                      const step=now=>{
                        const t=performance.now();draw();cumulative+=performance.now()-t;frames++;
                        if(now-start>2200)resolve({frames,wall_ms:now-start,mean_call_ms:cumulative/frames,fps:frames*1000/(now-start)});
                        else requestAnimationFrame(step);
                      };
                      requestAnimationFrame(step);
                    });
                })()""")
            return state
        finally:
            websocket.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("r83",type=Path)
    p.add_argument("chrome",type=Path)
    a=p.parse_args()
    old=launch(a.root,a.chrome,a.r83/"reality-view/index.html","r83",True)
    new=launch(a.root,a.chrome,a.root/"viewer/index.html","viewer")
    (a.root/"browser-measurements.json").write_text(json.dumps({"R83":old,"R84":new,
       "method":"Headless Chrome actual requestAnimationFrame forces both panel draw calls; video fixed on a decoded frame.",
       "gpu_mode":"Browser headless GPU disabled; not 2fps detection source"},indent=2),encoding="utf-8")
