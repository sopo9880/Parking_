from records import STORE,read,put,sha,HERE
from fresh import alarms,METHODS,ARMS
from fstats import summary,OUT
import hashlib
from collections import Counter
def main():
    seal=read(STORE/'seal.json');ts=read(STORE/'train.json');assert seal['training']==sha((STORE/'train.json').read_bytes()) and all(seal['code'][n]==sha((HERE/n).read_bytes()) for n in seal['code'])
    h=hashlib.sha256();cams={};comparisons=0
    for c in range(1,6):
        table={m:{a:Counter() for a in ARMS} for m in METHODS}
        for b in range(63,243,12):
            p=STORE/'blocks'/f'{c}-{b:03d}.json';z=read(p);h.update(hashlib.sha256(p.read_bytes()).digest())
            for m in METHODS:
                for a in ARMS:
                    scores=z[a][m];v=alarms(scores,ts[m]['threshold']);n=0;second=[]
                    for delta in scores:
                        n=n+1 if delta is not None and delta<=ts[m]['threshold'] else 0;second.append(n>=2)
                    assert v==second;comparisons+=len(v);ac=table[m][a]
                    ac.update(dict(blocks=1,samples=len(v),alerts=sum(v),warm_n=10,warm=sum(v[2:])))
                    if a in 'EJ':
                        first=next((i-4 for i in range(4,9) if v[i]),None)
                        ac.update(dict(stale_n=5,stale=sum(v[4:9]),eligible_n=4,eligible=sum(v[5:9]),recover_n=3,recover=sum(v[9:12]),recovered_on_first=int(not v[9])))
                        ac['first_'+(str(first) if first is not None else 'none')]+=1
        cams['cam'+str(c)]=table
    assert h.hexdigest()==seal['scores']
    d=dict(cameras=cams,state_checks=comparisons,training={m:{k:val for k,val in v.items() if k!='threshold'} for m,v in ts.items()},static_identical=seal['identical_static'])
    res=summary(d);put(OUT/'counts.json',d);put(OUT/'summary.json',res);put(OUT/'seal.json',seal)
    for m,v in res['methods'].items():print(m,{k:v[k] for k in ('normal','recovery','E','J')},'delays',[(a,{k:y for k,y in v['tables'][a].items() if k.startswith('first')}) for a in 'EJ'])
    print('criteria',res['criteria'],'crosschecks',comparisons)
if __name__=='__main__':main()
