"""Read the locked tests, then join public annotations. No field vehicle labels or images."""
from collections import Counter,defaultdict
from time import perf_counter
import sys
import csv

from extract import OUT, SEAL, open_rows, guard, check, observations
from correspond import io,np,ROOT,patches,combined,g
from stages import scope,relation,references
from evaluate_pd import export
from field_eval import tww_data,old
from rules import variants

GROUPS=('A_hot','old','B_high','S')
PERIODS=('present','before','after','distant_before','distant_after','independent')
PRIOR='b8ac5bdcbf67f8813128ecff632c5b818bee6bfb37607f0854ec0196aa35dbc2'


def common(aggregate,r,add=False):
    aggregate['n']+=1
    if add:
        for flag,bit in (('small',1),('edge',2),('adjacent',4)):
            aggregate[flag]+=int(bool(r['flags']&bit))
        if 'independent' in r:
            aggregate['aux_and_independent']+=int(r['present']['aux'] and r['independent']['aux'])
            aggregate['aux_at_independent']+=int(r['present']['aux'])
    else:
        aggregate.update(cores=int(r['min_core']>0),acted_v=int(r['acted_v']),acted_r=int(r['acted_r']),
                         both_acted=int(r['acted_v'] and r['acted_r']))
    for t in PERIODS:
        if t in r:
            aggregate[t+'_n']+=1
            for k,flag in r[t].items():
                aggregate[t+'_'+k]+=int(flag)
            if not add:
                aggregate[t+'_clone_and_dual']+=int(r[t]['clone'] and r[t]['dual'])


def regular(c,r,add):
    for side in ('before','after'):
        cmp='distant_'+side
        if cmp not in r or side not in r:
            continue
        c['common_'+side]+=1
        for k in (('self','aux') if add else ('single','dual','distinct')):
            near,far=bool(r[side][k]),bool(r[cmp][k])
            c[f'{side}_{k}_near_only']+=int(near and not far)
            c[f'{side}_{k}_far_only']+=int(far and not near)
            c[f'{side}_{k}_both']+=int(near and far)


def location(arr):
    if not arr:
        return dict(max_at_one=0,isolated=0,empty=0)
    s=g.overlaps(arr,arr)>=.50
    return dict(max_at_one=int(s.sum(axis=1).max()),isolated=int((s.sum(axis=1)==1).sum()),
                empty=int((~np.diag(s)).sum()))


def bands(r):
    if r['family']=='B':
        return ['B_high']
    return ['A_hot']+(['old'] if r['old'] else [])


def focus(stats,p,d,t,state,hw):
    if t<72*20:
        return
    kernel,ref,ledger=state
    i=t//20
    assert ledger[i]['grid']==i*20
    parent=ledger[i]['D']
    b=np.asarray(parent,float).reshape(-1,6)[:,:4]
    pos=np.asarray(ref[:4],float)[None]
    mid=.5*(pos[0,:2]+pos[0,2:])
    size=np.prod(pos[0,2:]-pos[0,:2])
    big=b[(b[:,:2]<=mid).all(1)&(b[:,2:]>=mid).all(1)&(np.prod(b[:,2:]-b[:,:2],axis=1)>=1.5*size)]
    for arm,r in variants(p,d['idx']).items():
        bx=old.boxes(r)
        small=g.bb(bx,pos)[:,0]>=.35
        large=(g.bb(bx,big)>=.35).any(1)
        pair=small[:,None]&large[None,:]
        np.fill_diagonal(pair,False)
        tight=False
        if pair.any():
            fg=patches(r,hw)
            hit=g.overlaps(fg,fg)
            ok=np.asarray([q.area>0 for q in fg])
            tight=bool((pair&(hit<=.10)&ok[:,None]&ok[None,:]).any())
        chosen='grid' if t%20==0 else 'between'
        c=stats[arm][chosen]
        c.update(n=1,small=int(small.any()),large=int(large.any()),both=int(pair.any()),separate=int(tight))
        if chosen=='grid':
            old_v=kernel.distinct(ref,parent,r['b'],r['b'],[(j,j)for j in range(len(bx))])
            assert (bool(small.any()),bool(large.any()),bool(pair.any()))==(old_v['full'],old_v['parent'],old_v['pair'])


def site(refs,source,prior):
    state=tww_data()
    stats=defaultdict(lambda:defaultdict(Counter))
    times=defaultdict(lambda:defaultdict(set))
    loc=defaultdict(lambda:defaultdict(list))
    arc=defaultdict(lambda:defaultdict(Counter))
    def update(cam,k,r,m,t):
        c=stats[cam][k]
        times[cam][k].add(t)
        loc[cam][k].append(m)
        common(c,r,k=='S')
        regular(c,r,k=='S')
    for record,(i,hw,sets) in zip(open_rows('R'),observations(refs),strict=True):
        assert record['i']==i
        for j,(cam,q,(p,d)) in enumerate(zip(io.NAMES,record['views'],sets,strict=True)):
            if j==0:
                focus(arc,p,d,i,state,hw)
            if not (q['pairs'] or q['add']):
                continue
            bank=patches(p['SN'],hw)+patches(p['H'],hw)
            for r in q['pairs']:
                assert i%20==0
                mask=combined(bank[r['i']],bank[r['j']])
                for k in bands(r):
                    update(cam,k,r,mask,i)
            for r in q['add']:
                update(cam,'S',r,bank[r['i']],i)
    assert i==2460
    for cam in io.NAMES:
        for k in GROUPS:
            v=stats[cam][k]
            v['n']+=0
            v['times']=len(times[cam][k])
            v.update(location(loc[cam][k]))
            if k=='S':
                n=prior['field']['R']['all_ticks'][cam]['added_S']
            else:
                q={'A_hot':'all_hot','old':'old_overlaps','B_high':'B_high'}[k]
                ref=source['field']['disagreements'][cam].get(q,{})
                n=ref.get('n',0)
                assert v['independent_dual']==ref.get('two',0)
                assert v['independent_single']==ref.get('one',0)
            assert v['n']==n,(cam,k,v['n'],n)
    for arm,sections in arc.items():
        prev=prior['field']['tww52'][arm]
        grid=sections['grid']
        assert grid['n']==52 and sections['between']['n']==969
        assert (grid['small'],grid['large'],grid['both'])==(prev['small'],prev['large'],prev['both_positions'])
    return dict(cases=stats,small_location=arc)


def target(b,m,i,j):
    mr=relation(m,i,j,.50)
    if mr=='two' or relation(b,i,j,.50)=='two':
        return 'two'
    if mr=='shared':
        return 'shared'
    return 'other'


def photo(pub,jobs,p,d,hw,b,gt,zone):
    rows=patches(p['SN'],hw)+patches(p['H'],hw)
    boxes=np.vstack([old.boxes(p[k])for k in ('SN','H')])
    allowed=g.allowed(boxes,zone,False)
    mask=g.overlaps(rows,gt)
    box=g.bb(boxes,b)
    for r in jobs['pairs']:
        i,j=r['i'],r['j']
        if not (allowed[i] and allowed[j]):
            continue
        keys=['B_high'] if r['family']=='B' else ['A']+(['A_hot'] if r['hot'] else ['A_other'])
        rel=target(box,mask,i,j)
        for k in keys:
            for sub in ('all',rel):
                common(pub[k][sub],r)
    v=[j for j in d['idx']['V'] if allowed[j]]
    s=[j for j in d['idx']['S'] if allowed[j]]
    assert s[:len(v)]==v
    lookup={key:i for i,key in enumerate(s)}
    before=g.match(mask[v],.50)
    after=g.match(mask[s],.50)
    previous=set(before.values())
    for r in jobs['add']:
        if not allowed[r['i']]:
            continue
        i=lookup[r['i']]
        assert i>=len(v)
        if i not in after:
            group=['unmatched']
        elif after[i] in previous:
            group=['reassigned']
        else:
            group=['fresh']
            if gt[after[i]].area<1024:
                group.append('small_truth')
        for sub in ['all']+group:
            common(pub['S'][sub],r,True)
    # This checks support of specific matches without making a replacement assignment.
    return len(before),len(after)


def public(refs,kind,report):
    sys.path.append(str(io.HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    photos=io.public_rows()[:1818] if kind=='public' else io.read(io.FRESH)['images']
    labels=get_refs(photos) if kind=='public' else references(photos)
    stats=defaultdict(lambda:defaultdict(Counter))
    n=before=after=0
    for x,(i,key,hw,batch) in zip(open_rows(kind),io.rows(kind,refs),strict=True):
        assert i==x['i']==key
        b,gt,zone=scope(photos[key],labels,hw,{})
        if gt is None:
            continue
        (p,d,_,im),=batch
        assert im is None
        v,s=photo(stats,x['views'][0],p,d,hw,b,gt,zone)
        n+=1
        before+=v
        after+=s
    for code in ('A','A_hot','A_other','B_high'):
        for tag in ('all','two','shared','other'):
            stats[code][tag]['n']+=0
        assert stats[code]['all']['n']==sum(stats[code][t]['n']for t in ('two','shared','other'))
    for tag in ('all','fresh','small_truth','reassigned','unmatched'):
        stats['S'][tag]['n']+=0
    assert stats['S']['all']['n']==sum(stats['S'][tag]['n'] for tag in ('fresh','reassigned','unmatched'))
    assert n==report['A']['images'] and (before,after)==(report['V']['mask50'],report['S']['mask50'])
    assert stats['S']['all']['n']==report['S']['pred']-report['V']['pred']
    if kind=='public':
        assert stats['A']['all']['n']==663 and stats['A']['two']['n']==156
    return dict(images=n,before=before,after=after,observed=stats)


def tables(data):
    raw=[dict(panel=cam,group=k,**v) for cam,q in data['field']['cases'].items() for k,v in q.items()]
    sight=[dict(arm=a,period=k,**v)for a,q in data['field']['small_location'].items() for k,v in q.items()]
    pub=[dict(sample=sample,group=k,reference=s,**v)
         for sample in ('public','new') for k,gp in data[sample]['observed'].items() for s,v in gp.items()]
    return dict(field=raw,sight=sight,public=pub)


def main():
    t0=perf_counter()
    packet=guard()
    refs=check()
    pd=io.read(io.fixed(io.OUT/'metrics.json',PRIOR))
    ive=io.read(io.fixed(io.ive.R/'metrics.json',pd['base']))
    data=dict(id='DSA01',base=PRIOR,seal=io.sha(SEAL),packet=packet,
              field=site(refs,pd,ive),field_vehicle_truth=None,vehicle_id_accuracy=None,counts_changed=False)
    print('field joined and checked',round(perf_counter()-t0,1),flush=True)
    for kind in ('public','new'):
        data[kind]=public(refs,kind,pd['public'][kind]['original']['pool'])
        print(kind,'joined and checked',round(perf_counter()-t0,1),flush=True)
    for key,records in tables(data).items():
        cols=list(dict.fromkeys(k for row in records for k in row))
        with (OUT/(key+'.csv')).open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    export(OUT/'metrics.json',data)
    print('DSA01',io.sha(OUT/'metrics.json'))


if __name__=='__main__':
    main()
