from pathlib import Path
from math import floor,ceil
OUT=Path(__file__).resolve().parents[1]/'reports/sparse-readback'
def spec(values,p):
    b=sorted(values);n=len(b);s=(n-1)*p;return [n,p,b[floor(s)],b[ceil(s)]]
def q(s):
    n,p,a,b=s;v=(n-1)*p;return round(a+(b-a)*(v-floor(v)),5)
def summary(d):
    ans={}
    for g,x in d['counts'].items():
        a={k:x[k] for k in ('frames','raw','gt','past_equal','past_compared','past_box_eq','past_mask_eq')}
        methods={}
        for k in 'FRG':
            r=x[k];m={j:q(v) for j,v in d['times'][g][k].items()};m.update(r)
            den=r['p']+x['gt'];m['f1']=round(200*r['tp']/den,4) if den else None;methods[k]=m
        a['methods']=methods;ans[g]=a
    z=ans['NDIS']['methods'];f,g=z['F'],z['G']
    def red(x,y):return round(100*(1-x/y),4) if y else None
    t=[sum(ans[c]['methods']['G']['diff_masks'] for c in ('CNR','day','night','UFPR05')),red(g['bytes'],f['bytes']),red(g['p50ms'],f['p50ms']),round(g['p95ms']-f['p95ms'],5),red(g['p95extraMiB'],f['p95extraMiB']),[red(ans[k]['methods']['G']['p50ms'],ans[k]['methods']['F']['p50ms']) for k in ('CNR','UFPR05')]]
    ok=[t[0]==0,t[1]>=80,t[2]>=20,t[3]<=0,t[4]>=25,min(t[5])>=10];ans['gates']=dict(values=t,passed=sum(ok),tests=ok);return ans

