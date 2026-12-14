"""Browser and encoding test for the local aggregate-only report. No access to site footage."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json
import argparse
import subprocess

ROOT=Path(__file__).resolve().parents[1]/'reports'/'position-preservation'
URL=(ROOT/'index.html').as_uri()
W,H=1440,900
TABS=('linked','joint','evidence','resolution','balance','decision')
WIDTHS=[(W,H),(390,844),(320,740),(844,390),(1024,740)]
INFO=json.loads((ROOT/'metrics.json').read_bytes())


def check(page,i):
    page.locator(f'#tab{i}[aria-current=page]').wait_for()
    assert page.locator('.kicker').text_content().startswith(f'0{i+1} / 06')
    v=page.evaluate('''() => [innerWidth,document.documentElement.scrollWidth,
        document.documentElement.scrollHeight,document.querySelector("footer").getBoundingClientRect().bottom,
        [...document.querySelectorAll(".panel,.grid,.switch,table,.nav,button,main,h1")].filter(
        e=>e.scrollWidth>e.clientWidth+2).map(e=>e.tagName+e.className)]''')
    assert v[0]>=v[1] and not v[-1],(i,v)
    if v[0]==W:
        assert v[2]<=H+1 and v[3]<=H+1,v
    content=page.locator('main').inner_text()
    assert all(t not in content for t in ('NaN','undefined','[object Object]','null','Infinity','@@'))
    sel=page.evaluate('()=>state')
    main=page.locator('h1').inner_text()
    if i==0:
        s=INFO['occupancy']['C'][sel['peer']]
        assert f"{s['different_photo_places']}개" in main
        assert f"{s['account']['exact_locations']:,}" in content
    elif i==1:
        s=INFO['totals'][sel['scene']]
        for key in 'ABCD':
            assert f"{s[key]['mae']:.3f}" in content
        assert f"{s['C']['positions']['joint']:,} / {s['C']['n']:,}장" in main
    elif i==2:
        p=INFO['totals']['epfl_all'][sel['rule']]['positions']
        assert f"{p['fp_growth']:,}개" in main
        assert f"{p['extra_precision']*100:.1f}%" in content
    elif i==3:
        p=json.loads((ROOT/'scale.json').read_bytes())['totals']['cnr_center'][sel['measure']]
        assert f"{p['positions']['recall']*100:.1f}%" in main
        assert f"{p['mae']:.3f}" in content
    elif i==4:
        p=INFO['occupancy']['C'][sel['variant']]
        assert f"{p['mapped']['mae']:.3f}" in content
        assert f"{p['raw']['mae']:.3f}" in content
    else:
        assert not INFO['outcome']['extension_allowed'] and '보류' in main
        assert content.count('미통과')==sum(not r for item in ('cnr_center','epfl_all')
                                           for r in INFO['outcome']['checks'][item].values())
    return v


def change(page,key,value):
    b=page.locator(f'button[data-option="{key}"][data-value="{value}"]')
    b.click()
    page.locator(f'button[data-option="{key}"][data-value="{value}"][aria-pressed=true]').wait_for()
    assert page.evaluate('()=>state')[key]==value


def run(check_only):
    frames=[]
    errors=[]
    network=[]
    tests=0
    def capture(page,length):
        if not check_only:
            frames.append((page.screenshot(type='jpeg',quality=99),length))
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(channel='msedge',headless=True)
        for width,height in WIDTHS:
            page=browser.new_page(viewport=dict(width=width,height=height),locale='ko-KR',timezone_id='Asia/Seoul',
                                  has_touch=width<900,reduced_motion='reduce')
            page.on('pageerror',lambda x:errors.append(str(x)))
            page.on('request',lambda x:network.append(x.url) if not x.url.startswith('file:') else None)
            page.route('**/*',lambda route:route.continue_() if route.request.url.startswith('file:') else route.abort())
            page.set_default_timeout(5000)
            page.goto(URL)
            page.evaluate('document.fonts.ready')
            for i,tab in enumerate(TABS):
                page.locator('#tab'+str(i)).click()
                dims=check(page,i)
                tests+=1
                if width==W:
                    if not check_only:
                        page.screenshot(path=ROOT/(tab+'.png'))
                    capture(page,7)
                keys=page.evaluate('()=>factors[tab]')
                options=page.evaluate('()=>scope')
                from itertools import product
                for values in product(*[options[k].keys() for k in keys]):
                    for key,val in zip(keys,values):
                        if page.evaluate('()=>state')[key]!=val:
                            change(page,key,val)
                    check(page,i)
                    tests+=1
                    if width==W and (i,values) in ((0,('direct',)),(1,('epfl_all',)),(1,('ndis_position',)),
                                                    (2,('B',)),(3,('A',)),(4,('both',))):
                        capture(page,5)
                if i==4:
                    saved=page.url
                    page.reload()
                    check(page,4)
                    assert page.url==saved and page.evaluate('()=>state.variant')=='both_past'
            page.locator('#next').click()
            check(page,0)
            page.keyboard.press('ArrowLeft')
            check(page,5)
            page.go_back()
            check(page,0)
            page.goto(URL+'#invalid/unknown')
            check(page,0)
            page.close()
            print('Checked',width,height,flush=True)
        version=browser.version
        browser.close()
    assert not network and not errors,(network,errors)
    if check_only:
        return
    out=ROOT/'comparison.mp4'
    with subprocess.Popen(['ffmpeg','-v','error','-y','-f','image2pipe','-framerate','1','-i','pipe:0',
        '-an','-vf','fps=12','-pix_fmt','yuv420p','-c:v','libx264','-crf','15','-preset','veryfast',
        '-movflags','+faststart',str(out)],stdin=subprocess.PIPE) as encoder:
        for frame,length in frames:
            for i in range(length):
                encoder.stdin.write(frame)
        encoder.stdin.close()
        assert encoder.wait()==0
    cmd=['ffprobe','-v','error','-select_streams','v:0','-show_entries',
             'stream=codec_name,width,height,duration,nb_frames','-of','json',str(out)]
    info=json.loads(subprocess.check_output(cmd))['streams'][0]
    assert (info['width'],info['height'])==(W,H)
    assert info['codec_name']=='h264' and int(info['nb_frames'])==sum(v for _,v in frames)*12
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(out),'-f','null','-'],check=True)
    proof=dict(video=info,edge=version,screen_sizes=WIDTHS,checks=tests,tabs=len(TABS),
               separate_screens=len(frames),network_requests=len(network),errors=len(errors))
    (ROOT/'screen.json').write_bytes((json.dumps(proof,indent=2)+'\n').encode())
    print(proof)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    assert __debug__
    run(parser.parse_args().check)
