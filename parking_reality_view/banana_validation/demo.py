"""Exercise the real viewer offline. No screenshots leave this computer."""
import json,os,time,subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path(os.environ['LOCALAPPDATA'])/'ParkingBananaValidation'
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1050})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8787/')
    page.wait_for_function("items.length===3 && items.every(o=>o.video.readyState>=2 && o.data.faces.length>0)")
    page.click('#play')
    page.wait_for_function('items.every(o=>o.video.currentTime>.3)')
    page.click('#play')
    page.select_option('#depth','B')
    page.select_option('#shape',index=1)
    page.select_option('#view','0')
    page.select_option('#view','-1')
    page.select_option('#depth','F')
    page.select_option('#shape',index=0)
    page.select_option('#depth','pair')
    page.check('#structure')
    page.uncheck('#structure')
    duration=page.evaluate('items.map(o=>o.video.duration)')
    cost=page.evaluate("""()=>{
      let start=performance.now();
      for(let i=0;i<100;i++)items.forEach(o=>overlay(o,i*.5));
      return (performance.now()-start)/100
    }""")
    process=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','image2pipe','-framerate','6','-i','-',
        '-pix_fmt','yuv420p','-vcodec','libx264','-preset','veryfast','-movflags','+faststart',str(out/'demo.mp4')],stdin=subprocess.PIPE)
    for i in range(72):
        t=780+i/6
        page.evaluate('(t)=>items.forEach(o=>o.video.currentTime=t)',t)
        page.wait_for_function('items.every(o=>!o.video.seeking && o.video.readyState>=2)')
        page.evaluate('(i)=>{yaw=.45*Math.sin(i/14);redraw();tick()}',i)
        if i%24==0:
            page.select_option('#layer',['prefix','spread','later'][i//24])
            page.wait_for_function('items.every(o=>o.node.querySelector("img").naturalWidth>0)')
        if i==30:page.screenshot(path=out/'execution.png',full_page=True)
        process.stdin.write(page.screenshot(type='jpeg',quality=86))
    process.stdin.close()
    assert process.wait()==0 and not errors,errors
    browser.close()
    print(duration,cost)
    (out/'browser.json').write_text(json.dumps(dict(duration=duration,overlay_ms_three=cost,errors=errors)))
