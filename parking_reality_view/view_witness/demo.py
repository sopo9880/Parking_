"""Browser and encoding test for the local aggregate-only report. No access to site footage."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json
import argparse
import subprocess

ROOT=Path(__file__).resolve().parents[1]/'reports'/'view-witness'
URL=(ROOT/'index.html').as_uri()
W,H=1440,900
TABS=('field','time','position','cars','union','limits')
WIDTHS=[(W,H),(390,844),(320,740),(844,390)]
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
    s=INFO['site']['scopes']['held']
    if i==0:
        scope=s[sel['measure']]
        assert f"{scope['direct']['mae']:.3f}" in main and f"{scope['local_extension']['mae']:.3f}" in main
        rows=page.locator('tbody tr').evaluate_all("rows=>rows.map(r=>[...r.cells].slice(1).map(v=>v.innerText))")
        assert rows==[[f"{r['direct']['mae']:.3f}",f"{t['mae']:.3f}",f"{r['local_extension']['mae']:.3f}"]
                      for r,t in zip(s['views'],INFO['site-check']['auxiliary_only']['views'])]
    elif i==1:
        x=INFO['site-check']['rotation'][sel['source']]
        assert f"{x['lower']+x['equal']}가지" in main
        assert f"{x['median']:.3f}" in content and f"{x['actual_mae']:.3f}" in content
    elif i==2:
        x=INFO['place']['site'][sel['period']]
        assert f"{x['with_evidence']}건" in main and f"{x['expected']:.2f}" in content
    elif i==3:
        x=INFO['results']['by_input'][sel['input']]['standard']['policies']
        assert f"{x['D'][sel['count']]['found']:,}건" in main
        assert f"{x['E'][sel['count']]['found']:,}" in content
        assert f"{x['Dpast'][sel['count']]['found']:,}건" in content
    elif i==4:
        x=INFO['results']['by_input'][sel['input']][sel['graph']]['policies']
        for method in ('A','D'):
            assert f"{x[method]['locations']['exact_locations']:,}건" in main
            assert f"{x[method]['assigned']['mae']:.3f}" in content
    elif i==5:
        x=INFO['limits']['feasibility'][sel['range']]
        assert f"{x['simultaneous_ceiling']} / {x['sum']['n']}" in main
        assert f"{x['sum']['mae_floor']:.3f}대" in content
        assert f"{x['unavoidable_by_panel'][3]}시점" in content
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
                    capture(page,5)
                for key,val in ([('measure','pooled')],[('source',k) for k in
                    ('pooled','camera_1','camera_2','camera_3')],[('period','all_eight')],
                    [('count','photos'),('input','small'),('count','de_repeated')],
                    [('graph','consensus'),('input','small'),('graph','standard'),
                     ('input','full'),('graph','consensus')],[('range','with_reduced')])[i]:
                    change(page,key,val)
                    check(page,i)
                    tests+=1
                    if width==W and (i,key,val) in ((0,'measure','pooled'),(1,'source','camera_2'),
                              (2,'period','all_eight'),(3,'count','photos'),(4,'input','small'),(5,'range','with_reduced')):
                        capture(page,4)
                if i==5:
                    saved=page.url
                    page.reload()
                    check(page,5)
                    assert page.url==saved and page.evaluate('()=>state.range')=='with_reduced'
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
