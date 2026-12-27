"""Second implementation of mask evidence and short-window checks. Uses anonymous arrays locally."""
import base64
import zlib
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations
from time import perf_counter

from extract import OUT,SEAL,open_rows,guard,check,observations,packet
from correspond import io,MODELS,np
from evaluate_pd import export

DURATIONS=dict(before=[-4,-3,-2,-1],after=[1,2,3,4],
               distant_before=[-123,-122,-121,-120],distant_after=[120,121,122,123])


@lru_cache(4096)
def binary(record):
    x,y,w,h,code=record
    data=np.frombuffer(zlib.decompress(base64.b64decode(code)),np.uint8) if w else np.array([],np.uint8)
    mask=np.unpackbits(data)[:h*w].reshape(h,w).astype(bool)
    return mask,int(mask.sum())


def product(a,b):
    x,y,w,h=a[:4]
    u,v,r,s=b[:4]
    l,t=max(x,u),max(y,v)
    i,j=min(x+w,u+r),min(y+h,v+s)
    if i<=l or j<=t:
        return 0
    p= binary(a)[0][t-y:j-y,l-x:i-x]
    q= binary(b)[0][t-v:j-v,l-u:i-u]
    return int(np.logical_and(p,q).sum())


def ratio(a,b):
    v=product(a,b)
    return v/(binary(a)[1]+binary(b)[1]-v) if v else 0.


def regions(a,b):
    x,y,w,h=a[:4]
    u,v,r,s=b[:4]
    l,t=min(x,u),min(y,v)
    far,low=max(x+w,u+r),max(y+h,v+s)
    def pad(rec):
        m,n,w,h=rec[:4]
        z=np.zeros((low-t,far-l),bool)
        px,py=max(l,m),max(t,n)
        ex,ey=min(m+w,far),min(n+h,low)
        if px<ex and py<ey:
            z[py-t:ey-t,px-l:ex-l]=binary(rec)[0][py-n:ey-n,px-m:ex-m]
        return z
    first,second=pad(a),pad(b)
    def inside(z):
        c=np.pad(z,1).astype('int64').cumsum(0).cumsum(1)
        c=np.pad(c,((1,0),(1,0)))
        return (c[3:,3:]+c[:-3,:-3]-c[:-3,3:]-c[3:,:-3])==9
    raw=[first&~second,second&~first]
    return pad, [inside(m) for m in raw],min(int(k.sum())for k in raw)


def calc(a,b,w,parts):
    pad,core,_=parts
    info=tuple((ratio(a,c),ratio(b,c)) for c in w)
    wi=[{i for i,x in enumerate(info) if x[k]>=.25} for k in (0,1)]
    one=wi[0]==wi[1] and len(wi[0])==1
    dual=clone=prefer=distinct=False
    for i,j in permutations(wi[0]|wi[1],2):
        if ratio(w[i],w[j])>.10:
            continue
        clone|=any(i in group and j in group for group in wi)
        if i not in wi[0] or j not in wi[1]:
            continue
        dual=True
        if info[i][0]<=info[i][1] or info[j][0]>=info[j][1]:
            continue
        prefer=True
        if any(not y.any()for y in core):
            continue
        u=pad(w[i])
        v=pad(w[j])
        if all((mask&own).sum()/mask.sum()>=.25 and (mask&other).sum()/mask.sum()<=.10
               for mask,own,other in ((core[0],u,v),(core[1],v,u))):
            distinct=True
    return dict(dual=dual,single=one,clone=clone,prefer=prefer,distinct=distinct)


def merged(res):
    return {k:any(v[k]for v in res.values())for k in next(iter(res.values()))}


def repeated(arr):
    return {k:any(first[n][k] and second[n][k] for first,second in zip(arr,arr[1:])for n in first)
            for k in merged(arr[0])}


def checks(jobs,p,d,x,read,t,groups,totals):
    bank=list(map(tuple,p['SN']['m']+p['H']['m']))
    def heads(q,keys):
        return {k:list(map(tuple,q[k]['m']))for k in keys}
    assert {r['i']for r in jobs['add']}==set(d['idx']['S'])-set(d['idx']['V'])
    if x:
        assert {(r['i'],r['j'])for r in jobs['pairs']if r['family']=='B'}=={
          (i,j) for i,j,ov,_,_ in x['result']['extra'] if j is not None and ov>=.50}
        assert {(r['i'],r['j'])for r in jobs['pairs']if r['family']=='A'}=={
          (i,j) for i,j,_,hot,_,_ in d['pairs'] if hot or read is None}
    for r in jobs['add']+jobs['pairs']:
        totals['checked']+=1
        add='j' not in r
        a=bank[r['i']]
        if add:
            def vote(z):
                return {k:dict(aux=k!='H' and any(ratio(a,v)>=.50 for v in m),
                               self=k=='H' and any(ratio(a,v)>=.50 for v in m))for k,m in z.items()}
            kinds=['S']+(['S_small'] if r['flags']&1 else [])
        else:
            b=bank[r['j']]
            parts=regions(a,b)
            assert min(int(k.sum())for k in parts[1])==r['min_core']
            def vote(z):
                return {k:calc(a,b,m,parts)for k,m in z.items() if r['family']=='A' or k!='H'}
            kinds=['B_high'] if r['family']=='B' else (['A_hot'] if r['hot'] else ['A_other'])
            if r['old']:
                kinds.append('old')
        val=vote(heads(p,MODELS))
        assert merged(val)==r['present']
        totals['instant']+=1
        if x is not None:
            second=vote(heads(x,['T']))
            assert merged(second)==r['independent']
            totals['independent']+=1
        else:
            assert 'independent' not in r
        if read is not None:
            for tag,steps in DURATIONS.items():
                if t+min(steps)<0 or t+max(steps)>2460:
                    assert tag not in r
                    continue
                values=[vote(heads(read(t+step),MODELS)) for step in steps]
                assert repeated(values)==r[tag]
                totals['windows']+=1
        for name in kinds:
            c=groups[name]
            c['n']+=1
            if add:
                c['grid']+=int(t%20==0 and read is not None)
                for k in ('present','before','after','independent'):
                    if k in r:
                        c[k+'_n']+=1
                        c[k+'_aux']+=int(r[k]['aux'])
                        c[k+'_self']+=int(r[k]['self'])
                continue
            c.update(both_raw=int(parts[2]>0),both_core=int(r['min_core']>0),
                     same_head_dual_clone=int(any(v['dual'] and v['clone'] for v in val.values())),
                     dual=int(r['present']['dual']),strict=int(r['present']['distinct']))
            if 'independent' in r:
                c.update(T_dual=int(r['independent']['dual']),T_strict=int(r['independent']['distinct']),
                         T_dual_clone=int(r['independent']['dual'] and r['independent']['clone']))


def field(refs,groups,totals):
    seq=iter(observations(refs))
    pd=iter(packet('R'))
    buf={}
    n=0
    for i,z in enumerate(open_rows('R')):
        if i>=124:
            buf.pop(i-124)
        while n<min(2461,i+124):
            k,_,rows=next(seq)
            assert k==n
            buf[k]=rows
            n+=1
        aux=next(pd)['views'] if i%20==0 else [None]*3
        for c,cam in enumerate(io.NAMES):
            p,d=buf[i][c]
            checks(z['views'][c],p,d,aux[c],lambda j:buf[j][c][0],i,groups[cam],totals)
    assert i==2460 and next(pd,None) is None and next(seq,None) is None


def external(refs,name,groups,totals):
    for row,(i,key,hw,inputs) in zip(open_rows(name),io.rows(name,refs),strict=True):
        (p,d,x,im),=inputs
        assert i==row['i'] and im is None
        checks(row['views'][0],p,d,x,None,i,groups,totals)


def main():
    t0=perf_counter()
    guard()
    refs=check()
    m=io.read(OUT/'metrics.json')
    assert m['seal']==io.sha(SEAL)
    per=defaultdict(lambda:defaultdict(Counter))
    totals=defaultdict(Counter)
    field(refs,per,totals['R'])
    for cam,data in m['field']['cases'].items():
        for tag,v in data.items():
            q=per[cam][tag]
            assert q['n']==v['n']
            if tag!='S':
                assert q['both_core']==v.get('cores',0)
                assert q['T_strict']==v.get('independent_distinct',0)
    print('site masks and windows checked',round(perf_counter()-t0,1),flush=True)
    for sample in ('public','new'):
        external(refs,sample,per[sample],totals[sample])
        print(sample,round(perf_counter()-t0,1),flush=True)
    export(OUT/'checks.json',dict(metrics=io.sha(OUT/'metrics.json'),all_unfiltered=per,
          verified=totals,elapsed_s=perf_counter()-t0))
    print('checked',sum(u['checked']for u in totals.values()))


if __name__=='__main__':
    main()
