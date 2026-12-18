"""Download only named, previously public original files. Never send local image bytes."""
import sys,time,requests,urllib.parse,collections
from common import R,C,h,dump,previous
import cv2,numpy as np
sys.path.insert(0,str(R/'vehicle_masks'));import bridge
ALLOW=2*1024*1024;CAP=100*1024*1024
def selection(rows):
    by=collections.defaultdict(list)
    for r in rows:by[tuple(r['day'])].append(r)
    sel={sorted(z,key=lambda r:r['uid'])[len(z)//2]['uid'] for z in by.values()}
    other=sorted((r for r in rows if r['uid'] not in sel),key=lambda r:h(('OXC01|'+str(r['day'])+'|'+str(r['uid'])).encode()))
    sel.update(r['uid'] for r in other[:24-len(sel)])
    assert len(sel)==24;return sorted(int(x) for x in sel)
def main():
    prev=previous();C.mkdir(exist_ok=True)
    plan={g:selection(v['rows']) for g,v in prev.items()};dest=C/'plan.json'
    dump(dest,plan);print('FROZEN',h(dest.read_bytes()),flush=True)
    session=requests.Session();by={};count=0;budget=0
    for g,sel in plan.items():
        vv={str(r['id']):r for r in bridge.picture_list(g)}
        for i,uid in enumerate(sel):
            r=vv[str(uid)];name=r['file_name'].replace('\\','/');assert name.startswith('PKLot/') and '..' not in name
            pair={};errors=[]
            for ext in ('jpg','xml'):
                target=C/f'{g}-{i}.{ext}'
                if not target.is_file():
                    public='PKLot/'+name.rsplit('.',1)[0]+'.'+ext
                    url='https://www.kaggle.com/api/v1/datasets/download/blanderbuss/parking-lot-dataset/'+urllib.parse.quote(public,safe='')
                    try:
                        with session.get(url,timeout=(8,16),stream=True) as resp:
                            resp.raise_for_status();out=bytearray()
                            for part in resp.iter_content(65536):
                                budget+=len(part)
                                if budget>CAP:raise ValueError('download cap')
                                out.extend(part)
                                if len(out)>ALLOW:raise ValueError('file too large')
                        if (ext=='jpg' and out[:2]!=b'\xff\xd8') or (ext=='xml' and b'<parking' not in out[:180]):raise ValueError('format')
                        target.write_bytes(out);count+=1
                    except (requests.RequestException,ValueError) as e:
                        if budget>CAP:raise
                        errors.append(type(e).__name__);continue
                pair[ext]=h(target.read_bytes())
            eq=byte=False
            if len(pair)==2:
                src=(bridge.META/name).read_bytes();byte=h(src)==pair['jpg']
                if not byte:
                    img=cv2.imdecode(np.frombuffer(src,np.uint8),1);other=cv2.imdecode(np.frombuffer((C/f'{g}-{i}.jpg').read_bytes(),np.uint8),1);eq=np.array_equal(img,other)
            by[f'{g}:{uid}']=dict(index=i,same_bytes=byte,same_pixels=bool(byte or eq),pair=pair,errors=errors)
            if (i+1)%8==0:print(g,i+1,'/',len(sel),'matched',sum(v['same_pixels'] for v in by.values()),flush=True)
    dump(C/'receipt.json',by);print('received',count,'bytes',budget,'identity',sum(v['same_pixels'] for v in by.values()),flush=True)
if __name__=='__main__':main()
