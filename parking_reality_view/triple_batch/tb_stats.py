from pathlib import Path
from copy import deepcopy
from math import floor,ceil
OUT=Path(__file__).resolve().parents[1]/'reports/triple-batch'
def quant_spec(values,p):
    z=sorted(values);x=(len(z)-1)*p;return [len(z),p,z[floor(x)],z[ceil(x)]]
def quant(spec):
    n,p,a,b=spec;x=(n-1)*p;return round(a+(x-floor(x))*(b-a),5)
def pct(x,n):return round(100*x/n,4) if n else None
def summary(data):
    ans={}
    for cat,v in data['timing'].items():
        n=data['counts'][cat]
        modes={}
        for k,f in v.items():
            ar=n[k];s={key:quant(spec) for key,spec in f.items()}
            s.update(dict(pred=ar['p'],boxTP=ar['box'],maskTP=ar['mask'],boxF1=pct(2*ar['box'],n['gt']+ar['p']),maskF1=pct(2*ar['mask'],n['gt']+ar['p'])))
            modes[k]=s
        comparisons={k:{'equal99':n[k+'99'],'both_proposals':n[k+'tot'],'f1_99':pct(2*n[k+'99'],n[k+'tot']),'gained':n[k+'gain'],'lost':n[k+'loss']} for k in ('QB','SA','SQ')}
        ans[cat]=dict(frames=n['frames'],gt=n['gt'],arms=modes,pairs=comparisons)
    a=ans['mix']['arms'];d1=round(100*(1-a['B']['p50ms']/a['Q']['p50ms']),4);d2=round(a['B']['p95ms']-a['Q']['p95ms'],4);ag=ans['mix']['pairs']['QB']['f1_99']
    dm=round(a['A']['maskF1']-a['S']['maskF1'],4);h=ans['hom']['arms'];dh=round(h['A']['maskF1']-h['S']['maskF1'],4);ratio=round(a['B']['p95MiB']/a['Q']['p95MiB'],6)
    ok=[d1>=15,d2<=0,ag>=99,dm>=-1,dh>=-1,ratio<=1.5];ans['gates']=dict(tests=ok,passed=sum(ok),observed=[d1,d2,ag,dm,dh,ratio]);return ans

