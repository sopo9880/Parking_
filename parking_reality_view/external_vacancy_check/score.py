from localio import R,C,O,dump,sha
import json,sys,numpy as np
from collections import Counter,defaultdict
sys.path[:0]=[str(R/'bay_anchor'),str(R/'bay_heatmap')]
from anchor_data import data_for
from math_bay import grid,zone_mask,label,matches
def main():
    f=C/'frozen.json';assert sha(f)==(C/'seal.txt').read_text()
    output={};checks=[]
    for g,z in json.loads(f.read_bytes()).items():
        rows=z['rows'];ref,h=data_for(g,[(None,0,str(r['uid']),1) for r in rows],'spots');b=np.asarray(z['anchors']);p=grid((b[:,:2]+b[:,2:])/2*[1280,720],(720,1280));method={m:Counter() for m in 'BVQ'};days=defaultdict(lambda:{m:Counter() for m in 'BVQ'});gt=Counter()
        for row in rows:
            assert len(row['V'])==len(row['Q'])
            key=str(row['uid']);d=str(row['day'])
            if key not in ref:gt['no_truth_frames']+=1;continue
            gt['scored_frames']+=1;info=ref[key];ins=np.flatnonzero(zone_mask(p,info[0],(720,1280)));t=label(info,(720,1280));gt['true_vacant']+=int((t[:,3]==0).sum())
            hit={int(ins[i]):int(t[j,3]) for i,j in matches(p[ins],t)}
            for m in method:
                cn=Counter();ids=set(row[m]);cn['selected']=len(ids);cn['outside']=len(ids-set(ins))
                for i in ids&set(ins):cn[{0:'vacant',1:'occupied',2:'unmatched'}[hit.get(i,2)]]+=1
                method[m].update(cn);days[d][m].update(cn)
        def inside(m):return sum(method[m][k] for k in ('vacant','occupied','unmatched'))
        def precision(m):return method[m]['vacant']/inside(m) if inside(m) else None
        v=method['V'];pr=precision('V');crit=[pr is not None and pr>=.75,pr is not None and precision('B') is not None and pr>=precision('B')+.05,pr is not None and precision('Q') is not None and pr>=precision('Q')+.05,method['B']['vacant']>0 and v['vacant']>=.5*method['B']['vacant'],inside('V')>=100,inside('V')>0 and v['unmatched']<=.1*inside('V')]
        checks.append(crit);output[g]=dict(anchors=len(b),eligible=z['eligible'],train=z['train'],test=z['test'],test_days=z['test_days'],ground_truth=gt,methods=method,criteria=crit,annotation_sha256=h,by_day=list(days.values()))
    result=dict(frozen_sha256=sha(f),sites=output,criteria=[all(v) for v in zip(*checks)]);dump(O/'results.json',result)
    for site,z in output.items():print(site,{k:v for k,v in z.items() if k not in ('by_day','annotation_sha256')})
    print('criteria',result['criteria'])
if __name__=='__main__':main()
