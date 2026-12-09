"""Verify private review and public canvas controls in real Chromium."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
from time import sleep
from urllib.request import urlopen

from browser84 import DevTools
from websocket import create_connection

from frames82 import save


def run(a):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    chrome=subprocess.Popen([str(a.chrome),"--headless=new","--disable-gpu","--disable-background-networking",
      "--remote-allow-origins=*",f"--remote-debugging-port={port}",f"--user-data-dir={a.root/'check-chromium'}","about:blank"],
      stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for _ in range(60):
            try:
                with urlopen(f"http://localhost:{port}/json/list",timeout=3) as response:
                    page=next(x for x in json.load(response) if x["type"]=="page")
                break
            except (OSError,StopIteration):
                sleep(.1)
        else:
            raise RuntimeError("Chrome endpoint unavailable")
        conn=create_connection(page["webSocketDebuggerUrl"],timeout=30)
        try:
            dev=DevTools(conn)
            dev.command("Emulation.setDeviceMetricsOverride",width=1440,height=900,deviceScaleFactor=1,mobile=False)
            def open_html(path,ready):
                dev.command("Page.navigate",url=path.resolve().as_uri())
                for _ in range(55):
                    if dev.expression(ready):
                        return
                    sleep(.15)
                raise RuntimeError(f"Could not open {path.name}")
            open_html(a.public/"reality-view.html","document.documentElement.dataset.rendered==='yes'")
            inspected=dev.expression("""(()=>{
                const spot=document.querySelector('.space'), b=spot.getBoundingClientRect();
                const before=document.querySelector('#evidence').textContent;
                const car=D.frames[i][2][0][0];
                const p=ground(car[1],car[2],12);
                spot.click();
                spot.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:b.left+p[0]*b.width/480,clientY:b.top+p[1]*b.height/270}));
                return {changed:before!==document.querySelector('#evidence').textContent,rawMedia:document.querySelectorAll('video').length,
                       details:document.querySelector('#evidence').textContent.includes('마지막 직접 관측')};
            })()""")
            if not inspected["changed"] or not inspected["details"] or inspected["rawMedia"]:
                raise AssertionError(inspected)
            open_html(a.root/"viewer"/"blind-review.html","document.querySelector('#case')?.options.length>=20")
            blind=dev.expression("""(()=>{
                const options=document.querySelector('#case'),button=document.querySelector('#labels button');
                const earlier=document.querySelector('#note').value;
                button.click();
                const saved=document.querySelector('#note').value.includes('판정 저장됨');
                return {cases:options.options.length,saved,earlier,contains_ai_scores:document.body.innerText.includes('OSNet')};
            })()""")
            if blind["cases"]!=33 or not blind["saved"] or blind["contains_ai_scores"]:
                raise AssertionError(blind)
            save(a.root/"viewer-controls.json",{"public_vehicle_click_details":True,
                "public_media_elements":inspected["rawMedia"],"blind_cases_accessible":blind["cases"],
                "blind_label_recorded_in_browser":True,"blind_score_hidden":True})
        finally:
            conn.close()
    finally:
        chrome.terminate()
        chrome.wait(timeout=10)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","public","chrome"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
