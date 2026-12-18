from err_common import *
sys.path.insert(0,str(ROOT/'crop_error_transfer'));from visual import desc,predict,np
from data import source,fetch
def main():
 rows,g=subset();binary,rr=source('public');assert rr==rows;src=json.loads((S/'fit.json').read_bytes());raw=(S/'models.json').read_bytes();assert sha(raw)==src['models'] and src['code']==code()
 mod={k:tuple([np.array(i)for i in v]+[0])for k,v in json.loads(raw).items()};gpu=json.loads((S/'gpu.json').read_bytes());assert gpu['source']==sha((S/'fit.json').read_bytes());out={}
 with binary.open('rb') as h:
    for k,ids in g.items():
       for i in ids:
          r=rows[i];im,=fetch(h,r);raw=(S/'public'/f'{i}.json').read_bytes();assert sha(raw)==gpu['records'][str(i)];z=json.loads(raw);assert z['px']==r['pixel']
          x=np.asarray([desc(im,b)+[c]for b,c in zip(z['box'],z['conf'],strict=True)]).reshape(-1,169);t=predict(mod['pooled'],x);a=predict(mod['pucpr'],x);b=predict(mod['ufpr04'],x);v=dict(F=[1-c for c in z['conf']],T=t,E=[(v+w)/2 for v,w in zip(a,b,strict=True)])
          dest=S/'blind'/f'{i}.json';put(dest,canonical(v));out[str(i)]=sha(dest.read_bytes())
 seal=dict(sha=sha(canonical(out)),gpu=sha((S/'gpu.json').read_bytes()),fit=sha((S/'fit.json').read_bytes()),photos=len(out),code=code())
 put(S/'blind.json',canonical(out));put(S/'seal.json',canonical(seal));put(O/'seal.json',canonical(seal));print('sealed',len(out),'target frames')
if __name__=='__main__':main()
