"""File-only browser test of the SR01 inspector using synthetic pictures by default."""
from pathlib import Path
import hashlib
import json
import struct
import zlib

HERE=Path(__file__).resolve().parent


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def png(colors):
    def chunk(key,b):
        return struct.pack('>I',len(b))+key+b+struct.pack('>I',zlib.crc32(key+b))
    header=struct.pack('>IIBBBBB',160,90,8,2,0,0,0)
    rows=(b'\0'+colors*160)*90
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+
            chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b''))


def example(kind):
    frames=[]
    files=[]
    for i,c in enumerate((b'\x15\x44\x4c',b'\x72\x43\x40')):
        p=png(c)
        files.append(dict(name=f'photo{i}.png',mimeType='image/png',buffer=p))
        frames.append(dict(sha=hashlib.sha256(p).hexdigest(),size=[160,90],
                           observed=[[15,24,48,45]],history='first' if not i else 'ok',
                           estimated=None if not i else dict(appearance=[[15,24,48,45]],
                                                           disappearance=[],supplemental=[])))
    if kind=='single':
        frames=frames[:1]
        files=files[:1]
    if kind=='hash':
        frames[1]['sha']='a'*64
    if kind=='extent':
        frames[1]['estimated']['appearance']=[[40,80,66,105]]
    proof=json.dumps(dict(frames=frames,schema='SR01.1')).encode()
    return [dict(name='pair.json',mimeType='application/json',buffer=proof),*files[::-1]]


def check(images=None):
    from playwright.sync_api import sync_playwright
    failures=[]
    uri=(HERE/'inspect_local.html').as_uri()
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True,
                                  args=['--disable-gpu','--disable-background-networking'])
        page=browser.new_page(offline=True,service_workers='block',locale='ko-KR')
        page.on('request',lambda req: failures.append('network') if req.url!=uri else None)
        page.on('pageerror',lambda e: failures.append('JS error: '+str(e)))
        page.set_default_timeout(5000)
        page.goto(uri)
        count=0
        for w,h in ((1440,900),(390,844),(320,740)):
            page.set_viewport_size(dict(width=w,height=h))
            for kind in ('pair','single','hash','extent'):
                page.locator('#input').set_input_files(example(kind))
                expected={'pair':2,'single':1}.get(kind,0)
                if expected:
                    page.wait_for_selector('canvas')
                    require(page.locator('canvas').count()==expected,'count')
                    require('지문 확인' in page.locator('#status').inner_text(),'proof')
                    if kind=='pair':
                        before=page.locator('canvas').last.evaluate("e=>e.toDataURL()")
                        page.locator('#arr').uncheck()
                        require(page.locator('canvas').last.evaluate("e=>e.toDataURL()")!=before,'toggle')
                        page.locator('#arr').check()
                else:
                    page.wait_for_selector('#status.bad')
                    require(page.locator('canvas').count()==0,'invalid image rendered')
                require(page.evaluate('document.documentElement.scrollWidth')<=w,'overflow')
                page.locator('#empty').click()
                require(page.locator('canvas').count()==0,'reset')
                count+=1
        if images:
            page.locator('#input').set_input_files([str(f) for f in images])
            page.wait_for_selector('canvas')
            require(page.locator('canvas').count()==2,'CLI picture count')
            page.locator('#empty').click()
        browser.close()
    require(not failures,failures[:5])
    print('local inspector',count,'checks; network requests 0; real pair checked:',bool(images))
    return count


if __name__=='__main__':
    check()
