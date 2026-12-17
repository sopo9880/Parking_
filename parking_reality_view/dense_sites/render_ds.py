"""Exercise the public exhibit offline; encode only these synthetic browser frames."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from cards_ds import build, html
from tables_ds import REPORT

SIZES = [(1600,900),(1280,720),(1024,768),(768,1024),(390,844),(320,660)]
STORY = [(0,0,7),(0,1,6),(0,2,7),(1,0,8),(1,1,7),(1,2,6),(2,0,8),(2,1,7),
         (3,0,7),(3,1,6),(4,0,7),(4,1,6),(5,0,8),(5,1,7),(6,0,7),(6,1,7),
         (7,0,8),(7,1,8),(8,0,9)]
POST = REPORT/'DS01.png'
VID = REPORT/'DS01.mp4'
HTML = REPORT/'index.html'
SECONDS = sum(r[-1] for r in STORY)
WIDTH = 1600
HEIGHT = 900


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def scratch():
    folder = Path(os.environ['DS_STORE']).resolve() / 'preview'
    need(not any((p/'.git').exists() for p in (folder,*folder.parents)), 'preview outside Git')
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def inspect(render=False):
    from playwright.sync_api import sync_playwright
    options = [len(v['options']) for v in build()]
    need([(i,j) for i,n in enumerate(options) for j in range(n)] ==
         [(i,j) for i,j,_ in STORY], 'missing view')
    folder = scratch()
    errors = []
    tests = 0
    with sync_playwright() as q:
        engine = q.chromium.launch(channel='msedge', headless=True, args=[
            '--disable-background-networking','--disable-gpu','--disable-sync','--no-first-run'])
        tab = engine.new_page(offline=True, service_workers='block', locale='ko-KR', reduced_motion='reduce')
        tab.set_default_timeout(6000)
        tab.on('pageerror', lambda ex:errors.append(str(ex)))
        tab.on('request',lambda req: errors.append('external request') if req.url!=HTML.as_uri() else None)
        tab.goto(HTML.as_uri())
        tab.wait_for_selector('#visual svg')
        tab.evaluate('document.fonts.ready')
        for w,h in SIZES:
            tab.set_viewport_size(dict(width=w,height=h))
            for i, n in enumerate(options):
                tab.locator(f'[data-page="{i}"]').click()
                for j in range(n):
                    tab.locator(f'[data-opt="{j}"]').click()
                    tab.evaluate('window.scrollTo(0,0)')
                    fields = tab.evaluate("""()=> {
                      let root=document.documentElement;
                      let all=[...document.querySelectorAll('button,h1,h2,#visual,aside,aside>*,.bartext,.axis,.deltaline,.flow .data,#move,#rows>div,nav')];
                      return {current,option,width:root.scrollWidth,height:root.scrollHeight,
                        overflow:all.filter(e=>e.scrollWidth-e.clientWidth>2).map(e=>e.className||e.tagName),
                        bad:/NaN|undefined|@@|Infinity|null|\\[object Object\\]/.test(document.body.innerText),
                        chosen:document.querySelectorAll('[aria-pressed=true]').length,
                        here:document.querySelectorAll('[aria-current=page]').length,
                        title:document.querySelector('h1').textContent===data[current].options[option].title,
                        rows:document.querySelectorAll('#rows>div').length===data[current].options[option].rows.length};
                    }""")
                    if (fields['current'] != i or fields['option'] != j or fields['width']>w
                        or (w>=1280 and fields['height']>h+1) or fields['overflow'] or fields['bad']
                        or fields['chosen']!=1 or fields['here']!=1 or not fields['title'] or not fields['rows']):
                        errors.append((w,h,i,j,fields))
                    if w == WIDTH or (w == 390 and j == 0):
                        tab.screenshot(path=folder/f'{w}-{i}-{j}.png',full_page=True)
                    tests += 1
            tab.locator('#next').click()
            need(tab.evaluate('current') == 0, 'wrap')
            tab.locator('#scrub').focus()
            tab.keyboard.press('ArrowLeft')
            need(tab.evaluate('[current,+$("scrub").value]') == [0,99], 'range keyboard')
            tab.locator('#back').focus()
            tab.keyboard.press('ArrowLeft')
            need(tab.evaluate('current') == len(options)-1, 'back keyboard')
        if render and not errors:
            tab.set_viewport_size(dict(width=WIDTH,height=HEIGHT))
            for j in range(3):
                tab.evaluate('k=>show(0,k)',j)
                for progress in range(0,101,5):
                    tab.evaluate('p=>move(p)',progress)
                    tab.screenshot(path=folder/f'anim-{j}-{progress}.png')
        engine.close()
    need(not errors, (len(errors), errors[:6]))
    print('layout checks',tests,'ok', flush=True)
    return dict(sizes=SIZES, states=tests, choices=options, errors=0, network=0, keyboard=True, slider=True)


def encode():
    folder = scratch()
    POST.write_bytes((folder/'1600-0-2.png').read_bytes())
    cmd = ['ffmpeg','-nostdin','-loglevel','error','-y','-f','image2pipe','-framerate','10',
           '-vcodec','png','-i','pipe:0','-vf','fps=30','-an','-map_metadata','-1','-c:v','libx264',
           '-preset','medium','-threads','4','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(VID)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i,j,seconds in STORY:
            still = (folder/f'1600-{i}-{j}.png').read_bytes()
            for q in range(seconds*10):
                if i == 0 and q < 29:
                    p = min(20,max(q-8,0))*5
                    proc.stdin.write((folder/f'anim-{j}-{p}.png').read_bytes())
                else:
                    proc.stdin.write(still)
        proc.stdin.close()
        need(proc.wait() == 0, 'encode error')


def decode():
    meta = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                                               '-of','json',str(VID)]))
    stream, = meta['streams']
    fields = ('codec_name','width','height','avg_frame_rate','pix_fmt')
    need([stream[k] for k in fields] == ['h264',WIDTH,HEIGHT,'30/1','yuv420p'], 'unexpected streams')
    need(abs(float(stream['duration'])-SECONDS) < .01 and int(stream['nb_frames']) == SECONDS*30,
         'duration')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-xerror','-i',str(VID),
                    '-f','null','-'], check=True)
    print('decoded', SECONDS,'seconds',SECONDS*30,'frames', flush=True)
    return dict(codec='h264', width=WIDTH, height=HEIGHT, fps=30, frames=30*SECONDS,
                seconds=SECONDS, audio=False, cuts=len(STORY))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['layout','render','verify','decode'], default='verify')
    mode = parser.parse_args().mode
    if mode == 'decode':
        decode()
    else:
        if mode in ('layout','render'):
            HTML.write_bytes(html())
        need(HTML.read_bytes() == html(), 'exhibit differs from aggregates')
        out = inspect(mode == 'render')
        if mode == 'render':
            encode()
        if mode != 'layout':
            out['video'] = decode()
            log = REPORT / 'screen.json'
            if mode == 'render':
                log.write_text(json.dumps(out, indent=2)+'\n', encoding='utf8', newline='\n')
            need(json.loads(log.read_bytes()) == json.loads(json.dumps(out)), 'display checks changed')
