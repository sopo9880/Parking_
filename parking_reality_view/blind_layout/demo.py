"""Browser and encoding test for the local aggregate-only report. No access to site footage."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json
import argparse
import subprocess

ROOT=Path(__file__).resolve().parents[1]/'reports'/'blind-layout'
URL=(ROOT/'index.html').as_uri()
W,H=1440,900
TABS=('overview','control','projection','counts','support')
WIDTHS=[(W,H),(390,844),(320,740),(844,390)]
INFO=json.loads((ROOT/'metrics.json').read_bytes())


def check(page,i):
    page.locator(f'#tab{i}[aria-current=page]').wait_for()
    page.wait_for_function("i=>document.querySelector('.kicker').textContent.startsWith('0'+(i+1)+' / 05')",arg=i)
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
        assert '49곳' in main and '0개' in main
        rows=page.locator('tbody tr').evaluate_all("rows=>rows.map(r=>[...r.cells].slice(1).map(v=>Number(v.innerText)))")
        expected=INFO['field-change']['controls'][sel['grid']]['pairs']
        assert rows==[[t['comparisons'],t['halves'][0]['passed'],t['halves'][1]['passed'],t['repeated']] for t in expected.values()]
    elif i==1:
        k=0 if sel['half']=='first' else 1
        assert str(INFO['field-control']['within']['pooled']['halves'][k]['correct_supported'])+'곳' in main
    elif i==2:
        r=INFO['offsets']['values']['box_mid_midplane'][sel['cut']]['counts']
        assert f"{r['recovered']} / {r['possible']}" in content
    elif i==3:
        x=INFO['counts']['scores'][sel['input']][sel['method']]
        for k in ['total','labeled']:
            assert f"{x['all'][k]['mae']:.3f}" in content,(sel,content)
        assert f"{x['previously_unlinked']['same']}쌍" in main
    elif i==4:
        k='additional' if sel['repeat']=='all' else 'additional_not_seen_in_any_baseline'
        item=INFO['paired-boxes']['links'][k]
        assert str(item['by_type']['all']['n'])+'건' in main
        assert str(item['repeated'])+'회' in main
    return v


def change(page,key,value):
    if key=='method':
        page.locator('select').select_option(value)
    else:
        page.locator(f'button[data-option="{key}"][data-value="{value}"]').click()
    page.wait_for_function('p=>state[p[0]]===p[1]',arg=[key,value])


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
                for key,val in page.locator('button[data-option]').evaluate_all(
                    '(items)=>items.map(b=>[b.dataset.option,b.dataset.value])'):
                    change(page,key,val)
                    check(page,i)
                    tests+=1
                    if width==W and val in ('five','last','uncut','steady','unseen'):
                        capture(page,3)
                    if key=='input':
                        for opt in ('bottom_plane','center_plane','center_local','bottom_local','bottom_plane'):
                            change(page,'method',opt)
                            check(page,3)
                            tests+=1
                if i==4:
                    saved=page.url
                    page.reload()
                    check(page,4)
                    assert page.url==saved and page.evaluate('()=>state.repeat')=='unseen'
            page.locator('#next').click()
            check(page,0)
            page.keyboard.press('ArrowLeft')
            check(page,4)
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
