"""Exercise inspect_local.html with an invented 256x144 picture and two independent toy masks."""
import base64
import hashlib
import json
from pathlib import Path
import zlib


def sample(x,y,w,h):
    raw = int('1'*(w*h)+'0'*(-w*h%8),2).to_bytes((w*h+7)//8,'big')
    return [x, y, w, h, base64.b64encode(zlib.compress(raw)).decode('ascii')]


def check(ok, what):
    if not ok:
        raise RuntimeError(what)


def exercise():
    from playwright.sync_api import sync_playwright
    path=Path(__file__).with_name('inspect_local.html').as_uri()
    errors=[]
    with sync_playwright() as app:
        browser=app.chromium.launch(channel='msedge', headless=True, args=['--disable-gpu'])
        page=browser.new_page(offline=True, service_workers='block')
        page.on('request',lambda r:errors.append(r.url[:12]) if r.url!=path else None)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(path)
        uri=page.evaluate("""()=>{const c=document.createElement('canvas');c.width=256;c.height=144;
            const g=c.getContext('2d');g.fillStyle='#000';g.fillRect(0,0,256,144);return c.toDataURL()}""")
        img=base64.b64decode(uri.split(',')[1])
        data=dict(method='Y',width=256,height=144,image_sha256=hashlib.sha256(img).hexdigest(),
                  boxes=[[10,10,70,49],[95,75,165,116],[180,90,198,116]],
                  masks=[sample(10,10,60,39),sample(95,75,70,41),[0,0,0,0,'']])
        def status():
            page.locator('#apply').click()
            page.locator('#apply:not([disabled])').wait_for(state='visible', timeout=3500)
            return page.locator('#status').inner_text()

        def pixel(x,y):
            return page.eval_on_selector('#image','(c,p)=>Array.from(c.getContext("2d").getImageData(...p,1,1).data)',[x,y])

        def upload(body):
            page.locator('#json').set_input_files(dict(name='demo.json',mimeType='application/json',
                                                       buffer=json.dumps(body).encode()))

        check('모두 선택' in status(),'empty input')
        page.locator('#photo').set_input_files(dict(name='mock.png',mimeType='image/png',buffer=img))
        upload(dict(data,image_sha256='0'*64))
        check('다른 사진' in status(),'source mismatch')
        upload(dict(data,masks=[sample(232,20,60,70)]*3))
        check('비정상' in status(),'bounds')
        upload(data)
        check('관측 3건 · 빈 마스크 1건' in status(),'display')
        check(pixel(45,40)[1]>60 and pixel(125,98)[0]>60,'colored support')
        page.locator('#pick').select_option('0')
        check(pixel(45,40)[1]>60 and pixel(125,98)==[0,0,0,255],'isolation')
        page.locator('#alpha').fill('0')
        check(pixel(45,40)==[0,0,0,255],'opacity')
        for w in [320,390,1280]:
            page.set_viewport_size(dict(width=w,height=800))
            check(page.evaluate('document.documentElement.scrollWidth')<=w,'overflow')
        page.locator('#clear').click()
        check(page.locator('#image').is_hidden() and page.evaluate('model===null'),'clear')
        browser.close()
    check(not errors,errors)
    print('VM01 local viewer: file hash, mask bounds, unpack, select, clear, three widths, network 0')


if __name__ == '__main__':
    exercise()
