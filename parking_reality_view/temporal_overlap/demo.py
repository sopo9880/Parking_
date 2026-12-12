"""Record programmatic browser playback. Local-video and aggregate output use separate contexts."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

PRIVATE=Path(os.getenv('OVERLAP_OUT',Path(os.environ['LOCALAPPDATA'])/'ParkingTemporalOverlap'))
REPORT=Path(__file__).resolve().parents[1]/'reports'/'temporal-overlap'
BASE='http://127.0.0.1:8791/'


def movie(path,frames,fps):
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','image2pipe','-framerate',str(fps),
                            '-i','pipe:0','-vf','fps=12','-pix_fmt','yuv420p','-vcodec','libx264','-crf','18',
                            '-preset','veryfast','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        for frame in frames:
            proc.stdin.write(frame)
    finally:
        proc.stdin.close()
        result=proc.wait()
    if result:raise ValueError('encoder failed')
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-show_entries',
                          'stream=codec_name,width,height,duration,nb_frames',str(path)]))['streams']
    if len(meta)!=1 or float(meta[0]['duration'])<12:raise ValueError('Incomplete video')
    return meta[0]


def until(page,expr,arg=None):
    import time
    end=time.monotonic()+22
    while time.monotonic()<end:
        ok=page.evaluate(expr,arg) if arg is not None else page.evaluate(expr)
        if ok:return
        page.wait_for_timeout(40)
    raise TimeoutError(expr)

def site(page):
    page.goto(BASE,wait_until='domcontentloaded')
    until(page,'window.ready && document.querySelector("#time").textContent.length>0')
    start=page.evaluate('log.start')
    durations=page.evaluate('vids.map(v=>v.duration)')
    assert len(durations)==3 and all(t>=1230 for t in durations)
    assert not page.evaluate('shown')
    page.click('#play')
    until(page,'playing && index>log.start && vids.every(v=>v.readyState>1)')
    page.click('#play')
    page.click('#next')
    until(page,'!playing && log.active.includes(index) && vids.every(v=>!v.seeking)')
    page.click('#prev')
    until(page,'vids.every(v=>!v.seeking)')
    page.keyboard.press("ArrowRight")
    until(page,'vids.every(v=>!v.seeking)')
    page.select_option('#rate','2')
    assert page.evaluate('vids.every(v=>v.playbackRate===2)')
    page.select_option('#rate','1')
    assert page.evaluate('document.body.scrollWidth<=innerWidth && document.body.scrollHeight<=innerHeight')
    def frames():
        for i in range(36):
            page.evaluate('(i)=>seek(i)',start+i)
            until(page,'vids.every(v=>!v.seeking && v.readyState>=2 && Math.abs(v.currentTime-log.records[index].t)<.08)')
            if i==4:page.click('#reveal')
            if i in (12,18,24):page.click(f'[data-method="{i//6-2}"]')
            assert page.evaluate('shown')==(i>=4)
            if i==6:
                assert page.evaluate('log.records[index].targets.length>0')
                page.screenshot(path=PRIVATE/'execution.png')
            yield page.screenshot(type='jpeg',quality=91)
    movieinfo=movie(PRIVATE/'demo.mp4',frames(),2)
    page.keyboard.press('r')
    assert not page.evaluate('shown')
    page.evaluate('(i)=>seek(i)',1136)
    assert page.evaluate('index===log.records.length-1')
    return dict(durations=durations,recorded=movieinfo)


def public(page):
    page.goto(BASE+'summary',wait_until='domcontentloaded')
    until(page,'window.ready===true')
    assert page.evaluate('document.querySelectorAll("img, video, iframe, canvas").length===0')
    visits=[]
    def frames():
        for i in range(4):
            page.click(f'[data-page="{i}"]')
            until(page,'i=>document.querySelector("[aria-pressed=true]").dataset.page===String(i)',arg=i)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth && document.documentElement.scrollHeight<=innerHeight')
            visits.append(page.locator('h1').inner_text())
            page.screenshot(path=REPORT/('comparison.png' if i==0 else f'comparison-{i+1}.png'))
            picture=page.screenshot(type='jpeg',quality=95)
            for _ in range(6):yield picture
            if i==1:
                for value in ['3','5','10','1']:
                    page.select_option('#gap',value)
                    for _ in range(2):yield page.screenshot(type='jpeg',quality=95)
                for value in ['top_left__bottom_left','bottom_left__top_left']:
                    page.select_option('#pair',value)
                    for _ in range(2):yield page.screenshot(type='jpeg',quality=95)
    view=movie(REPORT/'comparison.mp4',frames(),2)
    assert len(set(visits))==4
    page.set_viewport_size({'width':390,'height':840})
    for i in range(4):
        page.click(f'[data-page="{i}"]')
        assert page.evaluate('document.body.scrollWidth<=innerWidth')
    return dict(views=visits,recorded=view)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('mode',choices=['local','public'])
    mode=parser.parse_args().mode
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        context=browser.new_context(viewport={'width':1500,'height':1040},service_workers='block')
        allowed={'/summary'} if mode=='public' else {'/','/local','/top_left.mp4','/bottom_left.mp4','/bottom_right.mp4'}
        def allow(request):
            url=urlsplit(request.request.url)
            if url.netloc=='127.0.0.1:8791' and url.path in allowed:
                request.continue_()
            else:
                errors.append('unapproved request')
                request.abort()
        context.route('**/*',allow)
        page=context.new_page()
        page.on('pageerror',lambda e:errors.append(str(e)))
        result=site(page) if mode=='local' else public(page)
        browser.close()
    if errors:raise RuntimeError(errors)
    print(result)
    (PRIVATE/f'{mode}-browser.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
