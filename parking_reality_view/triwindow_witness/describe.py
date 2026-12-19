"""Post-seal descriptive strata only. No inference, rule changes, or new trials."""
from collections import Counter
from storage import *
from score import reference,ps
from kernel import boxes,iou
def components(old,new):
    b=iou(boxes(old)[:,:4],boxes(new)[:,:4])>=.20
    adj={('old',i):[] for i in range(len(old))}|{('new',i):[] for i in range(len(new))}
    for i,j in zip(*b.nonzero()):
        x,y=('old',i),('new',j);adj[x].append(y);adj[y].append(x)
    seen=set()
    for node in adj:
        if node in seen:continue
        stack=[node]; group=[]
        while stack:
            v=stack.pop()
            if v in seen:continue
            seen.add(v);group.append(v);stack.extend(adj[v])
        a=sum(t=='old' for t,i in group);z=len(group)-a
        if z!=a:yield (a,z)
def types(rows,y,j):
    out=Counter();mechan=Counter();seq=rows[j::3]
    for i in range(31,124):
        a,b=seq[i-1]['D'],seq[i]['D']
        if y[i,j]!=y[i-1,j] or len(a)==len(b):continue
        signs=set();reasons=set()
        for x,z in components(a,b):
            k='isolated' if not min(x,z) else 'one_many' if x==1 else 'many_one' if z==1 else 'many_many'
            mechan[k]+=1;signs.add(z>x);reasons.add(k)
        assert reasons
        out['mixed' if len(reasons)>1 else next(iter(reasons))]+=1
        if len(signs)>1:mechan['opposing_directions_events']+=1
    return dict(events=out,component_counts=mechan)
if __name__=='__main__':
    pred=checked_pred();y,gt=reference();rows=sorted(pred['site'],key=lambda r:(r['grid'],r['idx']))
    strata={j:types(rows,y,j) for j in (1,2)};assert [sum(v['events'].values()) for v in strata.values()]==[48,36]
    with_gt=[r for r in pred['epfl'] if r['key'] in gt];assert len(with_gt)==113
    from audit import tp
    pub=ps(with_gt,gt)
    for k,v in pub.items():assert sum(tp(r[k],gt[r['key']]) for r in with_gt)==v['tp']
    info=dict(components=strata,annotation_files_only=pub)
    write(REPORT/'diagnostics.json',info);print(info)

