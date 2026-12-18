from collections import defaultdict,Counter
import json,sys
from blackout_io import P,O,L,dump,sha
sys.path.insert(0,str(P.parent/'clock_geometry'));from parking_refs import load,match
sys.path.insert(0,str(P.parent/'anchor_transfer'));from paths import models
def err(m):return m.get('fp',0)+m.get('fn',0)
def ba(m):
    tp,tn,fp,fn=(m.get(k,0) for k in ('tp','tn','fp','fn'))
    if not (tp+fn and tn+fp):return None
    return .5*(tp/(tp+fn)+tn/(tn+fp))
def tally(rows,refs,truth):
    out=defaultdict(lambda:defaultdict(Counter));skip=Counter();updates=defaultdict(Counter);lag=Counter()
    days=sorted({r['day'] for r in rows})
    for r in rows:
        c,day,t=r['c'],r['day'],r['t'];slot=truth.get((c,day,t))
        skip['initialized_frames']+=1
        if slot is None:skip['no_reference_frames']+=1;continue
        pred=r['pred'];idx=refs[c];skip['annotated_frames']+=1;skip['unmatched_anchor_times']+=len(pred['H'])-len(idx)
        lag['target_age_'+str(r['h'])]+=1;lag['n_peers_'+str(len(r['peer_lags']))]+=1
        keys=['all','cam'+str(c),'group'+str(1+(c-1)//3),'day'+str(1+days.index(day))]
        for i,key in idx.items():
            y=slot[key];h=int(pred['H'][i])
            for m,bits in pred.items():
                z=int(bits[i]);conf=(('tn','fp'),('fn','tp'))[y][z]
                for scope in keys:out[scope][m][conf]+=1
                if z!=h:updates[m][('positive_' if z else 'negative_')+('fix' if z==y else 'harm')]+=1
    A=out['all']['A'];H=out['all']['H'];N=out['all']['N'];up=updates['A']
    grp=[(out['group'+str(g)]['H'],out['group'+str(g)]['A']) for g in range(1,4)]
    crit=[ba(A)>=ba(H)+.01,err(H)>0 and 10*err(A)<=9*err(H),sum(err(a)<err(h) for h,a in grp)>=2,
        all(100*a['fp']<=105*h['fp'] for h,a in grp),
        all(up[d+'_fix']>up[d+'_harm'] for d in ('positive','negative')),ba(A)>=ba(N)+.02]
    return dict(counts=out,coverage=skip,lag_distribution=lag,updates=updates,criteria=crit)
def main():
    f=L/'frozen.json';assert sha(f)==(L/'seal.txt').read_text();data=json.loads(f.read_bytes());md=models();boxes,truth=load();refs={}
    for tri in ('1-2-3','4-5-6','7-8-9'):
        for k,x in md[tri]['locations'].items():refs[int(k)]=match(x,boxes[int(k)])[0]
    r=tally(data['rows'],refs,truth);r['skipped_no_history_frames']=data['skipped'];r['frozen_sha256']=sha(f);dump(O/'results.json',r)
    print(r['counts']['all'],r['coverage'],r['updates'],r['criteria'],{m:round(ba(v),5) for m,v in r['counts']['all'].items()})
if __name__=='__main__':main()
