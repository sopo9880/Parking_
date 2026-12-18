from qrc_io import *
from qrc_stats import calc
import math,functools,itertools
METHODS=('D','P','L','N','K')
def empty():return dict(n=0,hit=0,above=0,below=0,width=0,max_width=0,outside_distance=0,fallback=0)
def add(d,e,y):
    l,h,f=e;d['n']+=1;d['hit']+=int(l<=y<=h);d['below']+=int(y<l);d['above']+=int(y>h);d['width']+=h-l;d['max_width']=max(d['max_width'],h-l);d['outside_distance']+=max(l-y,0,y-h);d['fallback']+=f

def main():
    import numpy as np
    cal,groups=source();obs=field();pr=json.loads((STORE/'intervals.json').read_bytes());fit=json.loads((STORE/'fit.json').read_bytes());seal=json.loads((STORE/'seal.json').read_bytes())
    for name in ('intervals','fit'):assert seal[name]==sha((STORE/(name+'.json')).read_bytes())
    for name,h in fit['code'].items():assert sha((HERE/name).read_bytes())==h
    previous=json.loads((STORE.parent/'ParkingCountBands20261218'/'intervals.json').read_bytes())
    q=sorted(abs(y-c)/(math.sqrt(c+1)+abs(c-a)) for g,c,a,z,y in cal)[math.ceil((1+len(cal))*29/30)-1];assert q==fit['q']
    def x(c,a,z):return math.log1p(c),(a-c)/math.sqrt(c+1),(z-c)/math.sqrt(c+1)
    groups0=[g for g,c,a,z,y in cal];xs=[x(c,a,z) for g,c,a,z,y in cal];std=fit['std']
    for j,col in enumerate(zip(*xs)):
        mu=math.fsum(col)/len(col);s=max(.2,math.sqrt(math.fsum((i-mu)**2 for i in col)/len(col)));assert abs(s-std[j])<1e-10
    xs=[tuple(t/s for t,s in zip(i,std)) for i in xs];rr=[(y-c)/math.sqrt(c+1) for g,c,a,z,y in cal];allg=sorted(set(groups0));idx=list(range(len(xs)))
    @functools.lru_cache(None)
    def via_python(c,a,z):
        v=[t/s for t,s in zip(x(c,a,z),std)];ds=[tuple((u-w)*(u-w) for u,w in zip(v,yy)) for yy in xs];nn=sorted(idx,key=lambda i:(sum(ds[i]),i))
        sel={'P':idx,'L':sorted(idx,key=lambda i:(ds[i][0],i))[:90],'N':nn[:90],'K':list(itertools.chain.from_iterable([i for i in nn if groups0[i]==g][:18] for g in allg))}
        rad=q*(math.sqrt(c+1)+abs(a-c));ans={'D':(c-rad,c+rad)}
        for k,lst in sel.items():
            assert len(lst)==(875 if k=='P' else 90) and len(set(lst))==len(lst)
            r=sorted(rr[i] for i in lst);low=r[math.floor((len(r)+1)/60)-1];high=r[math.ceil((len(r)+1)*59/60)-1];ans[k]=(c+math.sqrt(c+1)*low,c+math.sqrt(c+1)*high)
        return ans
    out=dict(calibration=fit['groups'],public={},site={},validated=0,cb_reproduced=0,discrepancies=0)
    def inspect(c,a,z,e,y):
        for k,(l,h) in via_python(c,a,z).items():
            lo,hi,f=e[k];assert 0<=lo<=hi
            # Match engine clipping of negative intervals to the physical zero floor.
            l,h=max(0.,l),max(0.,h)
            if not f:
                inside=lambda i:i>=0 and l-1e-10<=i<=h+1e-10
                assert inside(lo) and inside(hi) and not inside(lo-1) and not inside(hi+1) and inside(y)==(lo<=y<=hi),(k,l,h,lo,hi)
            else:assert math.ceil(l-1e-10)>math.floor(h+1e-10) and lo==hi==math.floor(.5*(l+h)+.5)
            out['validated']+=1
    for mode in ('natural','thinned'):
        out['public'][mode]={}
        for src,records in groups.items():
            s={k:empty() for k in METHODS}
            for i,((c,a,z,y),e) in enumerate(zip(records,pr[mode][src],strict=True)):
                if mode=='thinned':c,a,z=map(lambda t:(t*7)//10,(c,a,z))
                else:assert e['D'][:2]==previous[src][i]['D'];out['cb_reproduced']+=1
                inspect(c,a,z,e,y)
                for k in METHODS:add(s[k],e[k],y)
            out['public'][mode][src]=s
    out['site']={k:dict(panels=empty(),joint=0,tight=0) for k in METHODS}
    for i,(r,t) in enumerate(zip(obs,pr['field'],strict=True)):
        for j,((c,a,z,y),e) in enumerate(zip(r,t,strict=True)):
            assert e['D'][:2]==previous['field'][i][j]['D'];out['cb_reproduced']+=1;inspect(c,a,z,e,y)
            for k in METHODS:add(out['site'][k]['panels'],e[k],y)
        for k in METHODS:
            out['site'][k]['joint']+=int(all(e[k][0]<=v[3]<=e[k][1] for e,v in zip(t,r)))
            out['site'][k]['tight']+=int(all(e[k][1]-e[k][0]<=4 for e in t))
    out['unique_queries']=via_python.cache_info().currsize;result=calc(out);put(OUT/'measurements.json',out);put(OUT/'summary.json',result);put(OUT/'method-seal.json',dict(code=fit['code'],calibration=fit['groups']))
    print('QRC01',out['validated'],out['cb_reproduced'],out['unique_queries'],json.dumps(result['field']),result['criteria'],flush=True)
if __name__=='__main__':main()
