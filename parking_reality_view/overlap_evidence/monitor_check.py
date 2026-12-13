"""Build the private page and exercise media controls. Never read back image pixels."""
from pathlib import Path
from time import monotonic
import json
from playwright.sync_api import sync_playwright
from frozen import HERE,OUT,save,read


def run():
    if OUT.resolve().is_relative_to(HERE.parents[1].resolve()):raise ValueError('Private destination only')
    page=OUT/'monitor-private.html'
    series=read(OUT/'timeline-private.json')
    assert len(series)==2461 and all(len(r)==3 for r in series)
    assert all(a>=0 and ((b is None) if i<600 else 0<=b<=a)
               for i,p in enumerate(series) for a,b in p)
    template=(HERE/'monitor.html').read_text('utf8')
    page.write_text(template.replace('__DATA__',json.dumps(series,separators=(',',':'))),encoding='utf8')
    external=[];errors=[]
    with sync_playwright() as pw:
        edge=pw.chromium.launch(channel='msedge',headless=True)
        p=edge.new_page(viewport={'width':1440,'height':960},locale='ko-KR')
        p.on('pageerror',lambda e:errors.append(str(e)))
        p.on('request',lambda req:external.append(req.url) if not req.url.startswith('file:') else None)
        p.route('**/*',lambda r:r.continue_() if r.request.url.startswith('file:') else r.abort())
        p.set_default_timeout(8000)
        def until(check):
            stop=monotonic()+8
            while not p.evaluate(check):
                if monotonic()>stop or errors:raise RuntimeError((check,errors))
                p.evaluate('() => new Promise(resolve=>requestAnimationFrame(resolve))')
        p.goto(page.as_uri())
        until('v.readyState>=2')
        assert p.evaluate('v.videoWidth===1920&&v.videoHeight===1040&&v.duration===1230.5')
        p.locator('#play').click()
        until('v.currentTime>.5')
        p.locator('#start').click()
        until('!v.seeking && last===600')
        assert '배정' in p.locator('#c1').inner_text()
        p.keyboard.press('ArrowLeft')
        until('!v.seeking && last===599')
        assert '수집' in p.locator('#c1').inner_text()
        p.keyboard.press('ArrowRight')
        until('!v.seeking && last===600')
        for i in (0,1,2,-1):
            p.locator(f'[data-cam="{i}"]').click()
            assert p.evaluate('camera')==i
        for i in (.5,1,2,4,8):
            p.select_option('#speed',str(i))
            assert p.evaluate('v.playbackRate')==i
        p.evaluate('seek(2460)')
        until('!v.seeking && last===2460')
        for width,h in [(1440,960),(390,844)]:
            p.set_viewport_size({'width':width,'height':h})
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth')
        assert not p.locator('#error').text_content() and not external and not errors
        version=edge.version
        edge.close()
    result=dict(edge=version,external_requests=len(external),errors=len(errors),source_frames=len(series),
         play_pause=True,view_modes=4,rate_controls=5,initial_boundary_checked=True,last_frame_checked=True)
    save(OUT/'monitor-check.json',result)
    print(result)


if __name__=='__main__':run()
