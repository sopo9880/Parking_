"""Capture the actual local aggregate-only dashboard in Edge. No source frames are loaded."""
import argparse
from pathlib import Path
import json
import subprocess

from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parents[1]/'reports'/'overlap-evidence'
DOC=(HERE/'index.html').as_uri()
NAMES=['overview','changes','overlap','locations','peers','verify']
W,H=1440,960


def mount(browser,width,height,errors,network):
    page=browser.new_page(viewport={'width':width,'height':height},locale='ko-KR',timezone_id='Asia/Seoul')
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('request',lambda req:network.append(req.url) if not req.url.startswith('file:') else None)
    page.route('**/*',lambda r:r.continue_() if r.request.url.startswith('file:') else r.abort())
    page.set_default_timeout(4000)
    page.goto(DOC,wait_until='load')
    page.evaluate('document.fonts.ready')
    return page


def assert_content(page,i,desktop=True):
    assert page.locator('button[aria-selected=true]').get_attribute('id')=='tab'+str(i)
    assert page.locator('.card').count()==4
    t=page.locator('main').inner_text()
    assert all(k not in t for k in ('NaN','undefined','[object Object]','null'))
    v=page.evaluate('''() => [innerWidth,document.documentElement.scrollWidth,
       document.documentElement.scrollHeight,Math.round(document.querySelector(".call").getBoundingClientRect().bottom),
       [...document.querySelectorAll(".box,.card")].every(e=>e.scrollWidth<=e.clientWidth+1)]''')
    print(i,v)
    assert v[0]>=v[1] and v[-1],v
    if desktop:assert v[2]<=H+1,v
    return v


def capture(check=False):
    errors=[];network=[];frames=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=mount(browser,W,H,errors,network)
        if errors:raise ValueError(errors)
        for i,name in enumerate(NAMES):
            page.locator('#tab'+str(i)).click()
            assert_content(page,i)
            if not check:
                page.screenshot(path=HERE/(name+'.png'))
                frames.append((page.screenshot(type='jpeg',quality=99),5))
            if i==2:
                page.locator('[data-value="1"]').click()
                assert '4대' in page.locator('#example').inner_text()
                if not check:frames.append((page.screenshot(type='jpeg',quality=99),3))
            if i==5:
                for d in range(1,9):
                    page.locator(f'button[data-day="{d}"]').click()
                    assert str(d)+'일차' in page.locator('#dayInfo').inner_text()
                    if d in (4,7) and not check:frames.append((page.screenshot(type='jpeg',quality=99),2))
        page.locator('#next').click()
        assert_content(page,0)
        page.keyboard.press('ArrowLeft')
        assert_content(page,len(NAMES)-1)
        page.close()
        mobile=mount(browser,390,844,errors,network)
        for i in range(len(NAMES)):
            mobile.locator('#tab'+str(i)).click()
            assert_content(mobile,i,False)
        mobile.close()
        for i in range(len(NAMES)):
            page2=mount(browser,W,H,errors,network)
            page2.locator('#tab'+str(i)).click()
            options=page2.locator('button[data-option]').evaluate_all('(items)=>items.map(b=>[b.dataset.option,b.dataset.value])')
            for key,val in options:
                button=page2.locator(f'button[data-option="{key}"][data-value="{val}"]')
                button.click()
                assert button.get_attribute('aria-pressed')=='true'
                assert_content(page2,i)
            page2.close()
        engine=browser.version
        browser.close()
    if errors or network:raise ValueError((errors,network))
    if check:return
    target=HERE/'comparison.mp4'
    args=['ffmpeg','-v','error','-y','-f','image2pipe','-framerate','1','-i','pipe:0','-an',
          '-vf','fps=12','-pix_fmt','yuv420p','-vcodec','libx264','-crf','16',
          '-preset','veryfast','-movflags','+faststart',str(target)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as process:
        for raw,n in frames:
            for _ in range(n):process.stdin.write(raw)
        process.stdin.close()
        if process.wait():raise ValueError('Video encoder failed')
    out=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
             'stream=codec_name,width,height,duration,nb_frames','-of','json',str(target)])
    probe=json.loads(out)['streams'][0]
    assert probe['codec_name']=='h264' and int(probe['nb_frames'])==12*sum(t for p,t in frames)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(target),'-f','null','-'],check=True)
    info=dict(edge=engine,screen=[W,H],mobile=[390,844],tabs=len(NAMES),date_buttons=8,
              nonlocal_requests=len(network),errors=len(errors),video=probe)
    (HERE/'metrics'/'screen.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    capture(p.parse_args().check)
