from observe import *
from grid_flow import methods,bins
from gcf_stats import counts,calc,M
from collections import Counter
import numpy as np
sys.path.insert(0,str(ROOT/'bay_anchor'));from anchor_data import data_for
sys.path.insert(0,str(ROOT/'midframe_witness'));from witness import eligible
def main():
 rows,gp,_=split();s=json.loads((STORE/'seal.json').read_bytes());raw=(STORE/'pack.json').read_bytes();assert sha(raw)==s['packet'] and all(sha((P/n).read_bytes())==h for n,h in s['code'].items());pack=json.loads(raw);by={};anns={}
 for g,blocks in gp.items():
    refs=[(rows[i]['pixel'],i,rows[i]['key'],0) for blk in blocks for i in blk];lab,anns[g]=data_for(g,refs,'cars');ctx=Counter({k:0 for k in 'n blocks excluded unchanged new gone persisted shifted verified flow_box flow_gt'.split()});met={t+m:Counter() for t in ('box','gt') for m in M}
    for blk in blocks:
        rs=[rows[i] for i in blk];pp=[pack[str(i)] for i in blk];assert all(p['pixel']==r['pixel'] and p['wh']==r['size'] for r,p in zip(rs,pp))
        if any(r['key'] not in lab for r in rs):ctx['excluded']+=1;continue
        entries=[lab[r['key']] for r in rs];w,h=rs[0]['size'];zs=[z or [0,0,w,h] for z,_ in entries];roi=(max(0,*[z[0] for z in zs]),max(0,*[z[1] for z in zs]),min(w,*[z[0]+z[2] for z in zs]),min(h,*[z[1]+z[3] for z in zs]))
        sets=[eligible(it,roi) for _,it in entries]
        if roi[0]>=roi[2] or roi[1]>=roi[3] or any(a is None for a in sets):ctx['excluded']+=1;continue
        gt=[]
        for ss,(_,it) in zip(sets,entries):
            frame={}
            for r in it:
                if r['car_id'] in ss:
                    x,y,d,e=r['bbox'];frame[r['car_id']]=(x+d/2,y+e/2)
            assert set(frame)==ss;gt.append(frame)
        ctx['blocks']+=1
        for j in range(4):
            a,b=gt[j:j+2];real=(len(b.keys()-a.keys()),len(a.keys()-b.keys()));ctx.update(n=1,new=real[0],gone=real[1],unchanged=int(real==(0,0)));shared=a.keys()&b.keys();ctx['persisted']+=len(shared)
            def cell(pt):
                x,y,u,v=roi;px,py=pt;return int(8*(px-x)/(u-x)),int(8*(py-y)/(v-y))
            ctx['shifted']+=sum(cell(a[k])!=cell(b[k]) for k in shared)
            for tag,pts in [('box',[q['pts'] for q in pp[j:j+2]]),('gt',[list(a.values()),list(b.values())])]:
                out,k=methods(*pts,roi);ctx['verified']+=1;ctx['flow_'+tag]+=k
                if tag=='gt':assert out['G'][0]-out['G'][1]==real[0]-real[1]
                for m in M:met[tag+m].update(counts(out[m],*real))
    by[g]=dict(ctx=dict(ctx),m={k:dict(v) for k,v in met.items()});print(g,ctx['n'],flush=True)
 d=dict(cameras=by,code=s['code'],annotations=anns,detector_sha256=s['model_output']);q=calc(d);assert q['ctx']['blocks']==206 and q['ctx']['n']==824;put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(q));print(q,flush=True)
if __name__=='__main__':main()

