"""Automated API/DOM checks only. Never screenshot or return footage."""
from playwright.sync_api import sync_playwright
from record import LAB, read, write, prepare


def run():
    prepare()
    file=LAB/'evidence-private.html'
    info=read(LAB/'playback.json')
    assert file.stat().st_size==info['local_bytes']
    errors=[]
    sent=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':950},locale='ko-KR')
        page.on('pageerror',lambda e:errors.append(e.name))
        page.on('request',lambda x:sent.append('external') if not x.url.startswith(('file:','data:')) else None)
        page.route('**/*',lambda r:r.continue_() if r.request.url.startswith(('file:','data:')) else r.abort())
        page.set_default_timeout(9000)
        page.goto(file.as_uri())
        page.locator('.panels article').nth(2).wait_for()
        checked=page.evaluate("""async () => {
          let inspected=0,photos=0,extra=0,thumbs=0,corrupt=0,primary=0;
          for(let i=0;i<rows.length;i++){
             move(i);
             if(idx!==i||timecode(300+10*i)!==$('time').textContent||document.documentElement.scrollWidth>innerWidth)corrupt++;
             let panels=[...document.querySelectorAll('article')];
             if(panels.length!==3)corrupt++;
             await Promise.all(panels.map(p=>p.querySelector('img').decode()));
             panels.forEach((p,c)=>{
                let img=p.querySelector('img'),ref=rows[i].panels[c];
                photos++;
                if(img.naturalWidth!==864||img.naturalHeight!==486||
                p.querySelectorAll('.primary').length!==ref.direct.length||
                p.querySelectorAll('.hint').length!==ref.extra.length)corrupt++;
                primary+=ref.direct.length;
             });
             for(let n=0;n<items().length;n++){
                document.querySelectorAll('button[data-item]')[n].click();
                if(focusExtra!==n||document.querySelectorAll('.middle').length!==1||
                 document.querySelectorAll('.marker circle[r="19"]').length!==1)corrupt++;
                let scans=[...document.querySelectorAll('#strip img')];
                await Promise.all(scans.map(q=>q.decode()));
                if(scans.some(q=>!q.naturalHeight)||document.querySelectorAll('#strip figure').length!==9)corrupt++;
                thumbs+=scans.length;extra++;
             }
             inspected++;
          }
          return {inspected,photos,primary,extra,thumbs,corrupt};
        }""")
        assert checked['inspected']==info['rows'] and checked['extra']==info['suggestions']
        assert checked['photos']==info['checked'] and checked['thumbs']==info['thumbnail_count']
        assert checked['corrupt']==0
        page.locator('#seek').click()
        assert page.locator('.hint').count()>0
        for target,cl in [('det','primary'),('aux','hint')]:
            page.locator('#'+target).click()
            assert page.locator('.'+cl).first.is_hidden()
            page.locator('#'+target).click()
            assert page.locator('.'+cl).first.is_visible()
        page.locator('[data-view="1"]').click()
        assert page.locator('article:visible').count()==1
        page.locator('#all').click()
        assert page.locator('article:visible').count()==3
        page.locator('#track').focus()
        page.keyboard.press('Home')
        assert page.evaluate('idx')==0
        page.locator('#next').click()
        page.keyboard.press('ArrowLeft')
        assert page.evaluate('idx')==0
        page.locator('#play').click()
        page.get_by_text('05:10',exact=True).wait_for()
        page.locator('#play').click()
        assert page.evaluate('running===null')
        page.locator('#seek').click()
        for w in (320,390,768,1024,1440):
            page.set_viewport_size({'width':w,'height':860})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
    assert not errors and not sent
    report=dict(**checked,network_requests=len(sent),errors=len(errors),viewport_widths=5,
                checks=['step','next suggestion','hide main','hide additional','zoom','time control','play pause'])
    write(LAB/'local-check.json',report,replace=True)
    print(report)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
