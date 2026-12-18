from cbi_io import *
from bands import METHODS
from cbi_stats import calc
import statistics,math
def empty():return dict(n=0,hit=0,below=0,above=0,width=0,max_width=0,outside_distance=0)
def add(z,lo,hi,y):
    assert 0<=lo<=hi;w=hi-lo;z['n']+=1;z['hit']+=int(lo<=y<=hi);z['below']+=int(y<lo);z['above']+=int(y>hi);z['width']+=w;z['max_width']=max(z['max_width'],w);z['outside_distance']+=max(lo-y,0,y-hi)
def main():
    z=json.loads((STORE/'seal.json').read_bytes());assert z['fit']==sha((STORE/'public-fit.json').read_bytes()) and z['intervals']==sha((STORE/'intervals.json').read_bytes());fit=json.loads((STORE/'public-fit.json').read_bytes());it=json.loads((STORE/'intervals.json').read_bytes())
    def w(k,c,a):return 1 if k=='F' else (c+1)**.5 if k=='S' else (c+1)**.5+abs(a-c)
    rows=cal();rankchecks=0
    for k in ('F','S','D','W'):
        sub=[rows] if k!='W' else [[r for r in rows if r[0]==g] for g in fit['calibration']]
        vals=[]
        for sec in sub:
            x=[abs(t-c)/w(k,c,a) for _,c,a,t in sec];rank=math.ceil((len(x)+1)*29/30);v=sorted(x)[rank-1];assert sum(i<v for i in x)<rank<=sum(i<=v for i in x);vals.append(v);rankchecks+=1
        assert abs(fit['scales'][k]-max(vals))<1e-9
    out=dict(calibration=fit['calibration'],scales=fit['scales'],public={},site={},discrepancies=0,checks=0,ranks=rankchecks)
    def validate(k,e,c,a,y):
        lo,hi=e;radius=0 if k=='E' else fit['scales'][k]*w(k,c,a)
        # Closed integer endpoints and immediate neighbors: independent of ceil/floor construction.
        within=lambda i:i>=0 and abs(i-c)<=radius+1e-10
        assert within(lo) and within(hi) and not within(lo-1) and not within(hi+1) and (lo<=y<=hi)==within(y)
        out['checks']+=1
    for src,rs in masks().items():
        q={k:empty() for k in METHODS}
        for (c,a,y),rr in zip(rs,it[src],strict=True):
            for k in METHODS:validate(k,rr[k],c,a,y);add(q[k],*rr[k],y)
        out['public'][src]=q
    tr=site();local={}
    for k in METHODS:
        pan=empty();per=[empty() for _ in range(3)];joint=[];tight=0
        for trip,row in zip(tr,it['field'],strict=True):
            rr=[];width=[]
            for j,((c,a,y),u) in enumerate(zip(trip,row,strict=True)):
                lo,hi=u[k];validate(k,(lo,hi),c,a,y);add(pan,lo,hi,y);add(per[j],lo,hi,y);rr.append(lo<=y<=hi);width.append(hi-lo)
            joint.append(all(rr));tight+=int(max(width)<=4)
        # Publish only unordered block summaries, no sequence of local counts or per-time bounds.
        block=[sum(joint[i:i+10])/len(joint[i:i+10]) for i in range(0,len(joint),10)]
        local[k]=dict(panels=pan,per_panel=per,joint=sum(joint),tight=tight,blocks=len(block),block_coverage=[min(block),statistics.median(block),max(block)])
        assert pan['hit']==sum(p['hit'] for p in per) and pan['width']==sum(p['width'] for p in per)
    out['site']=local;result=calc(out);put(OUT/'measurements.json',out);put(OUT/'summary.json',result);put(OUT/'method-seal.json',dict(code=fit['code'],public_scales=fit['scales']))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()

