from io_public import *
from collections import Counter
from core import cells
from data import unpack
from codec import choose,unpack as decode
def render(items,size,wire=False):
    w,h=size;img=np.zeros((h,w),np.uint8)
    for it in items:
        x,y,dx,dy,_=it
        if not dx:continue
        a=unpack(it)
        if wire:a=decode(choose(a,16,(x,y))[1],16)[2]
        img[y:y+dy,x:x+dx] |= a
    return cells(img).tolist()
def run():
    rows=inventory();hs={key:hashlib.sha256() for key in 'YCH'};sh={s:hashlib.sha256() for s in ('dev','eval')};nums=Counter()
    for i,r in enumerate(rows):
        obj=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert (obj['pixel'],obj['index'],obj['part'])==(r['pixel'],i,0)
        out=obj['out'];add(hs,out,bytes.fromhex(r['pixel']));s=stage(r)
        if not s:continue
        co=[render(out['masks'][k],r['size'],wire) for k,wire in [('Y',True),('Y',False),('C',False),('H',False)]]
        b=canonical(dict(pixel=r['pixel'],counts=co));put(pp(i),b);sh[s].update(hashlib.sha256(b).digest());nums[group(r)]+=1
    expected=json.loads((ROOT/'reports'/'vehicle-masks'/'public-fingerprints.json').read_bytes())['methods']
    assert all(v.hexdigest()==expected[k] for k,v in hs.items())
    ans=dict(inputs={k:v.hexdigest() for k,v in hs.items()},seals={k:v.hexdigest() for k,v in sh.items()},frames=nums)
    put(OUT/'seal.json',canonical(ans));print(ans,flush=True)
if __name__=='__main__':run()

