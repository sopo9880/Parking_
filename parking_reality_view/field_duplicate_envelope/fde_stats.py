def interval(y,m,o):
 assert len(y)==len(m)==len(o)>0
 lower=upper=hit=joint=width=changed=0
 for a,b,c in zip(y,m,o,strict=True):
    assert len(a)==len(b)==len(c)==3;ok=[]
    for v,lo,hi in zip(a,b,c,strict=True):
       v,lo,hi=map(int,(v,lo,hi));assert lo<=hi;width+=hi-lo;changed+=lo!=hi;lower+=v<lo;upper+=v>hi;hit+=lo<=v<=hi;ok.append(lo<=v<=hi)
    joint+=all(ok)
 return dict(inside=hit,below=lower,above=upper,joint=joint,width=width,nonzero=changed,n=len(y)*3)
def calc(d):
 from collections import Counter
 out={}
 for a,arr in d['methods'].items():
    total=Counter()
    for panel in arr['cam']:total.update(panel)
    out[a]=dict(**total,joint=arr['joint'],pos=arr['pos'])
 o=out['O'];m=out['M'];z=d['bounds'];flags=[m['ae']<=.9*o['ae'],m['joint']>=o['joint']+3,m['pos']['p20']>=o['pos']['p20'],m['false_change']<=o['false_change'],z['joint']>=.8*d['tested'],z['width']/z['n']<=2]
 return dict(methods=out,bounds=z,criteria=flags)
