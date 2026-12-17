"""Render and exercise a file-only report. This program does not open camera data or weights."""
import argparse
import json
import os
import subprocess
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPORT = SRC.parent/'reports/vehicle-masks'
HTML = REPORT/'index.html'
VIDEO = REPORT/'VM01.mp4'
POSTER = REPORT/'VM01.png'
DIMS = [(1600,900),(1280,720),(1024,768),(768,1024),(390,844),(320,740)]
STATES = [3,4,3,3,3,4,3,3,2]
# page, selection, whole seconds. Only the first two pages have animated synthetic cars.
STORY = [(0,0,4),(0,1,4),(0,2,6),(1,0,3),(1,1,3),(1,2,4),(1,3,4),
         (2,0,5),(2,1,5),(3,0,6),(3,1,6),(4,0,5),(4,1,5),(4,2,5),
         (5,0,6),(6,0,4),(6,1,4),(6,2,7),(7,0,5),(7,2,7),(8,0,7),(8,1,8)]
SECONDS = sum(t for _,_,t in STORY)
FRAME_RATE = 24


def need(ok, note):
    if not ok:
        raise ValueError(note)


def summary(metrics, speed, diagnostic, bridge, time_b):
    def ratio(x, y):
        return x/y if y else None
    def show(r):
        return dict(tp75=r['tp75'], gt=r['gt'], pairs=r['pairs'], pair75=r['pair75'],
                    small_n=r['small'], small75=r['small75'],
                    f75=ratio(2*r['tp75'], r['pred']+r['gt']),
                    pair=ratio(r['pair75'], r['pairs']), small=ratio(r['small75'], r['small']))
    keys = ('cnr','ndis','pk_camera','ndis_day','ndis_night')
    all_cnr = metrics['groups']['cnr']
    cam1 = metrics['groups']['cnr_cam1']
    drop = ((all_cnr['C']['pair75']-all_cnr['Y']['pair75'])-(cam1['C']['pair75']-cam1['Y']['pair75']))
    return dict(links=diagnostic['links'], add_time={k:time_b[k] for k in ['p95_ms','below_500_ms']},
                drop_one=drop/(all_cnr['C']['pairs']-cam1['C']['pairs']), add_gate=bridge['candidate'],
                extra={k:{m:show(q['groups'][m]) for m in 'HEM'} for k,q in bridge['summary'].items()},
                g={g:{m:show(metrics['groups'][g][m]) for m in 'RYHSFNC'} for g in keys},
                ci={g:dict(lo=t['f75']['interval'][0], hi=t['f75']['interval'][1], n=t['blocks'])
                    for g,t in metrics['uncertainty'].items()},
                gate={m:metrics['gate'][m] for m in ['contour','separation']},
                field=metrics['field'], runtime=speed['results'], delta=metrics['comparisons'])


def text(payload):
    source = (SRC/'viewer.template').read_text('utf8')
    need(source.count('@@PAYLOAD@@') == 1, 'template marker')
    raw = json.dumps(payload, separators=(',',':'), sort_keys=True, allow_nan=False)
    need('<' not in raw, 'invalid payload')
    return source.replace('@@PAYLOAD@@', raw)


def article():
    inputs = ['metrics','runtime','diagnostics','bridge','bridge-speed']
    return text(summary(*[json.loads((REPORT/(name+'.json')).read_bytes()) for name in inputs]))


def work():
    path = Path(os.environ.get('VM01_STORE', Path(os.environ.get('LOCALAPPDATA','.'))/'ParkingVehicleMasks20261217'))
    p = (path/'preview').resolve()
    need(not any((f/'.git').exists() for f in (p,*p.parents)), 'previews must be outside Git')
    p.mkdir(parents=True, exist_ok=True)
    return p


def exercise(path, dest, capture=False):
    from playwright.sync_api import sync_playwright
    failures, checked = [], 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True,
                                    args=['--disable-gpu','--disable-background-networking'])
        context = browser.new_context(offline=True, service_workers='block', locale='ko-KR')
        page = context.new_page()
        page.on('request', lambda req: failures.append('external request') if req.url != path.as_uri() else None)
        page.on('pageerror', lambda exc: failures.append(str(exc)))
        page.set_default_timeout(4000)
        page.goto(path.as_uri())
        page.wait_for_selector('#spread')
        page.evaluate('document.fonts.ready')
        for width, height in DIMS:
            page.set_viewport_size(dict(width=width, height=height))
            for scene, n in enumerate(STATES):
                page.locator('[data-tab="'+str(scene)+'"]').click()
                for j in range(n):
                    page.locator('[data-item="'+str(j)+'"]').click()
                    physical = page.evaluate("""() => {
                        const items = [...document.querySelectorAll('h1,h2,h3,button,.big,.card,.val,.charts,tbody,main,table,.nav')];
                        const bad=items.filter(x=>x.scrollWidth>x.clientWidth+2).map(x=>x.tagName+' '+x.className);
                        const error=/undefined|NaN|Infinity|\\[object Object\\]|@@|null/.test(document.body.innerText);
                        return [scene,choice,document.documentElement.scrollWidth,document.documentElement.scrollHeight,
                                bad,error,document.querySelectorAll('[aria-pressed=true]').length,
                                document.querySelectorAll('[aria-current=page]').length]
                    }""")
                    a, b, rw, rh, bad, malformed, selected, current = physical
                    if (a,b)!=(scene,j) or bad or malformed or rw>width or selected!=1 or current!=1 or (width>=1280 and rh>height+1):
                        failures.append([width,height,scene,j,rw,rh,bad,malformed])
                    if width==1600 or (width==390 and j==0):
                        page.screenshot(path=dest/f's{width}-{scene}-{j}.png', full_page=True)
                    checked += 1
            page.locator('#next').click()
            need(page.evaluate('scene') == 0, 'forward wrap')
            page.locator('#prev').click()
            need(page.evaluate('scene') == len(STATES)-1, 'reverse wrap')
            page.keyboard.press('ArrowRight')
            need(page.evaluate('scene') == 0, 'right arrow')
            page.locator('#spread').focus()
            page.keyboard.press('ArrowRight')
            need(page.evaluate('gap') == 54 and page.evaluate('scene') == 0, 'slider')
            page.evaluate('gap=53;show(0,2)')
            page.locator('#next').focus()
            page.keyboard.press('ArrowLeft')
            need(page.evaluate('scene') == len(STATES)-1, 'left arrow')
        need(not failures, failures[:12])
        if capture:
            page.set_viewport_size(dict(width=1600, height=900))
            for c, j, _ in STORY:
                if c >= 2:
                    break
                page.evaluate('([s,j])=>{gap=53;show(s,j,true)}', [c,j])
                for n, val in enumerate([45,37,29,21,13,5,13,21,29,37,45,53]):
                    page.evaluate("""n => {const el=document.getElementById('spread');
                                    el.value=n; el.dispatchEvent(new Event('input'))}""", val)
                    page.screenshot(path=dest/f'car-{c}-{j}-{n}.png')
        browser.close()
    print('screen checks', checked, 'overflow, JS errors and external requests: 0')
    return dict(sizes=DIMS, choices=STATES, states=checked, errors=0, external_requests=0,
                navigation=['tabs','buttons','arrows','slider','wrap'])


def render(dest):
    POSTER.write_bytes((dest/'s1600-0-2.png').read_bytes())
    cmd = ['ffmpeg','-v','error','-nostdin','-y','-f','image2pipe','-framerate','6','-vcodec','png',
           '-i','pipe:0','-vf',f'fps={FRAME_RATE}','-map_metadata','-1','-an','-c:v','libx264',
           '-crf','15','-threads','4','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for s,j,seconds in STORY:
            still = (dest/f's1600-{s}-{j}.png').read_bytes()
            for i in range(seconds*6):
                if s<2 and 3<=i<15:
                    proc.stdin.write((dest/f'car-{s}-{j}-{i-3}.png').read_bytes())
                else:
                    proc.stdin.write(still)
        proc.stdin.close()
        need(proc.wait()==0, 'video encoding')


def inspect():
    streams = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                                                  '-of','json',str(VIDEO)]))['streams']
    video, = streams
    keys = ('codec_name','width','height','avg_frame_rate','pix_fmt')
    actual = [video[k] for k in keys]
    need(actual == ['h264',1600,900,'24/1','yuv420p'], actual)
    need(int(video['nb_frames']) == FRAME_RATE*SECONDS and abs(float(video['duration'])-SECONDS)<.01,
         'duration or frames')
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',str(VIDEO),'-f','null','-'], check=True)
    print('video decoded', SECONDS, 's', FRAME_RATE*SECONDS, 'frames')
    return dict(seconds=SECONDS, fps=FRAME_RATE, frames=FRAME_RATE*SECONDS, codec=video['codec_name'],
                width=1600, height=900, audio=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--render', action='store_true', help='Regenerate aggregate-only media in the authoring checkout.')
    parser.add_argument('--video-only', action='store_true')
    args = parser.parse_args()
    if not args.video_only:
        if args.render:
            HTML.write_bytes(article().encode())
        need(HTML.read_bytes()==article().encode(), 'HTML is not bound to the released totals')
        outcome = exercise(HTML, work(), args.render)
        if args.render:
            render(work())
    video = inspect()
    if args.render and not args.video_only:
        outcome['video'] = video
        (REPORT/'screen.json').write_bytes((json.dumps(outcome, indent=2)+'\n').encode())
