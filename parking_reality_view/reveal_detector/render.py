"""Render a network-free report from public totals only. No real photographs are opened."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import hashlib

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'reports/reveal-detector'
HTML=OUT/'index.html'
POSTER=OUT/'SR01.png'
VIDEO=OUT/'SR01.mp4'
SIZES=[(1600,900),(1280,720),(1024,768),(768,1024),(390,844),(320,740)]
OPTIONS=[3,3,4,4,4,4,4,2,4]
STORY=[(0,0,6),(0,1,4),(0,2,4),(1,0,5),(1,1,5),(1,2,6),
       (2,0,6),(2,1,6),(2,3,5),(3,0,5),(3,1,5),(4,0,6),(4,1,6),(4,3,5),
       (5,0,6),(5,1,6),(6,0,7),(6,3,6),(7,0,9),(7,1,8),(8,0,8),(8,1,9),(8,2,6),(8,3,8)]
SECONDS=sum(n for a,b,n in STORY)


def require(test,msg):
    if not test:
        raise ValueError(msg)


def raw(k):
    return json.loads((OUT/(k+'.json')).read_bytes())


def article():
    m=raw('metrics')
    s=raw('split')
    fields=('hit','gt','pred','tiny_hit','tiny_gt','open_hit','open_gt','replacement_hit',
            'replacement_gt','false_persistent','add','gain','hidden_hit','hidden_gt',
            'partial_hit','partial_gt','untouched_hit','untouched_gt')
    def small(arms):
        return {k:{a:b for a,b in e.items() if a in fields} for k,e in arms.items()}
    def section(data):
        return {k:small(v) if k!='counts' else v for k,v in data.items()}
    runtime=raw('runtime')
    x=raw('exchange')
    follow={k:x[k] for k in ('total','ci','gate','windows','leave_one_gain')}
    diagnostic=raw('failure')['total']
    control=raw('challenge')['total']
    info=dict(follow=follow,diagnostic=diagnostic,control=control,ci=m['ci'],groups={g:section(m['groups'][g]) for g in m['groups']},
              stress={g:small(m['stress'][g]) for g in m['stress']},gate=m['gate'],
              photos=s['splits']['test']['images'],pairs=s['splits']['test']['pairs'],
              runtime=dict(timing=runtime['timing']),panels=sum(v['frames'] for v in runtime['panels']),
              train=raw('T-fit')['config']['count']['pairs'],dev=s['splits']['dev']['pairs'],
              audit={k:raw('audit')[k] for k in ('checks','differences')})
    payload=json.dumps(info,sort_keys=True,allow_nan=False,separators=(',',':'))
    require('<' not in payload and '://' not in payload,'unsafe payload')
    src=(ROOT/'viewer.template').read_text('utf8')
    require(src.count('@@NUMBERS@@')==1,'placeholder')
    return src.replace('@@NUMBERS@@',payload).encode()


def work():
    folder=Path(os.getenv('SR_STORE',Path(os.getenv('LOCALAPPDATA','.'))/'ParkingReveal20261217'))/'review'
    folder=folder.resolve()
    require(not any((p/'.git').exists() for p in (folder,*folder.parents)), 'private preview path')
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def exercise(dest,render=False):
    from playwright.sync_api import sync_playwright
    errors=[]
    checks=0
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True,
                                   args=['--disable-gpu','--disable-background-networking'])
        page=browser.new_page(offline=True,service_workers='block',locale='ko-KR')
        uri=HTML.as_uri()
        page.on('request',lambda req: errors.append('network') if req.url!=uri else None)
        page.on('pageerror',lambda e: errors.append(str(e)))
        page.set_default_timeout(4500)
        page.goto(uri)
        page.wait_for_selector('#time')
        page.evaluate('document.fonts.ready')
        for w,h in SIZES:
            page.set_viewport_size(dict(width=w,height=h))
            for i,n in enumerate(OPTIONS):
                page.locator('[data-s="'+str(i)+'"]').click()
                for j in range(n):
                    page.locator('[data-k="'+str(j)+'"]').click()
                    status=page.evaluate("""()=>{
                        let r=document.documentElement, z=document.body.innerText;
                        let items=[...document.querySelectorAll('h1,h2,button,.stat,.big,.label,.flow,aside,figure')];
                        return [scene,choice,r.scrollWidth,r.scrollHeight,
                            items.filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>e.className||e.tagName),
                            /undefined|NaN|Infinity|@@|null|\\[object Object\\]/.test(z),
                            document.querySelectorAll('[aria-current=page]').length,
                            document.querySelectorAll('[aria-pressed=true]').length,
                            document.querySelectorAll('aside p').length]
                    }""")
                    a,b,width,height,spill,bad,current,active,note=status
                    if (a,b)!=(i,j) or bad or spill or width>w or (w>=1280 and height>h+1) or (current,active)!=(1,1) or note<1:
                        errors.append([w,h,i,j,status])
                    if w==1600 or (w==390 and j==0):
                        page.screenshot(path=dest/f'{w}-{i}-{j}.png',full_page=True)
                    checks+=1
            page.locator('#next').click()
            require(page.evaluate('scene')==0,'next wrap')
            page.locator('#prev').click()
            require(page.evaluate('scene')==len(OPTIONS)-1,'previous wrap')
            page.keyboard.press('ArrowRight')
            require(page.evaluate('scene')==0,'forward')
            page.locator('#time').focus()
            page.keyboard.press('ArrowLeft')
            require(page.evaluate('[scene,stage]')==[0,99],'slider')
            page.locator('#prev').focus()
            page.keyboard.press('ArrowLeft')
            require(page.evaluate('scene')==len(OPTIONS)-1,'back')
        require(not errors,errors[:10])
        if render:
            page.set_viewport_size(dict(width=1600,height=900))
            for i,j,_ in STORY:
                if i not in (0,6):
                    continue
                page.evaluate('([i,j])=>show(i,j)',[i,j])
                for n in range(17):
                    page.evaluate("""v=>{let s=document.getElementById('time');
                                    s.value=v;s.dispatchEvent(new Event('input'))}""",round(n*100/16))
                    page.screenshot(path=dest/f'a-{i}-{j}-{n}.png')
        browser.close()
    print('screen checks',checks,'failures',len(errors),flush=True)
    return dict(sizes=SIZES,scenes=OPTIONS,states=checks,errors=0,network=0,keyboard=True,slider=True)


def encode(folder):
    POSTER.write_bytes((folder/'1600-0-0.png').read_bytes())
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','image2pipe','-framerate','8','-vcodec','png',
         '-i','pipe:0','-vf','fps=24','-map_metadata','-1','-an','-c:v','libx264','-crf','15',
         '-threads','4','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        for i,j,sec in STORY:
            still=(folder/f'1600-{i}-{j}.png').read_bytes()
            for n in range(sec*8):
                if i in (0,6) and n<24:
                    process.stdin.write((folder/f'a-{i}-{j}-{max(n-7,0)}.png').read_bytes())
                else:
                    process.stdin.write(still)
        process.stdin.close()
        require(process.wait()==0,'encode error')


def check_video():
    row,=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                                            '-of','json',str(VIDEO)]))['streams']
    require([row[k] for k in ('codec_name','width','height','avg_frame_rate','pix_fmt')]==
            ['h264',1600,900,'24/1','yuv420p'],'video format')
    require(abs(float(row['duration'])-SECONDS)<.01 and int(row['nb_frames'])==SECONDS*24,'duration')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(VIDEO),'-f','null','-'],check=True)
    print('full decode',SECONDS,'s',SECONDS*24,'frames',flush=True)
    return dict(codec='h264',fps=24,w=1600,h=900,seconds=SECONDS,frames=SECONDS*24,audio=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--test-layout',action='store_true')
    parser.add_argument('--video-only',action='store_true')
    args=parser.parse_args()
    if args.video_only:
        check_video()
    else:
        if args.render or args.test_layout:
            HTML.write_bytes(article())
        require(HTML.read_bytes()==article(),'screen totals differ')
        dest=work()
        log=exercise(dest,args.render)
        if args.render:
            encode(dest)
        if not args.test_layout:
            log['video']=check_video()
            if args.render:
                (OUT/'screen.json').write_bytes((json.dumps(log,indent=2)+'\n').encode())
