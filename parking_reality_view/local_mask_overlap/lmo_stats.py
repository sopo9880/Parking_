def quant(hist,frac):
 a=sorted((int(k),v)for k,v in hist.items());n=sum(v for k,v in a);idx=(n-1)*frac;lo=int(idx);hi=min(lo+1,n-1);d=0;ret=[]
 for k,v in a:
    for q in (lo,hi):
       if d<=q<d+v:ret.append(k)
    d+=v
 return (ret[0]+(idx-lo)*(ret[1]-ret[0]))/100
def calc(d):
 out={}
 for key,v in d['sets'].items():
    out[key]={a:dict(median_ms=quant(v['hist'][a],.5),p95_ms=quant(v['hist'][a],.95),bytes=v['bytes'][a])for a in 'FLP'}
 p,s=out['public'],out['field'];sets=d['sets'];gate=[all(v['mismatch']==0 and v['panels']>0 for v in sets.values()),p['P']['p95_ms']<=.6*p['F']['p95_ms'],s['P']['p95_ms']<=.6*s['F']['p95_ms'],all(v['P']['bytes']<=.1*v['F']['bytes']for v in out.values()),all(v['P']['median_ms']<=.8*v['L']['median_ms']for v in out.values()),all(v['wins']>=.8*v['n']for v in sets.values())];return dict(sets=out,criteria=gate)

