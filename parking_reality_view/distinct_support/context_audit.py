"""Post-score localization check, without images, detector calls, count labels or changes."""
from collections import Counter,defaultdict
from functools import lru_cache
from extend import FINAL, CACHE, lock
from extract import check, OUT, open_rows, observations, packet
from correspond import io,np,g,patches
from measure_dsa import location
from rules import Set,proposals,separated
from score_extended import stream
from evaluate_pd import export


def barrier(p,d,t,hw):
    v=d['idx']['V']
    y,z=Set.load(p['SN'],hw),Set.load(t,hw)
    choices,flags=proposals(y,z,v,hw)
    t0=len(y.p)
    conditions=dict(flags)
    past=[y.p[j] for j in v]
    applicable=set(choices['S'][len(v):])
    reasons={}
    extra=[]
    for j in z.by_score():
        m=z.p[j]
        if not conditions[j+t0]:
            reason='no_cue'
        elif not separated(m,past):
            reason='previous_overlap'
        elif not separated(m,past+extra):
            reason='competing_addition'
        else:
            reason='assignment'
            extra.append(m)
        assert ((j+t0) in applicable)==(reason=='assignment')
        reasons[j]=reason
    return reasons


def context(c,arr):
    before,after=arr
    k='paired'
    if before is not None:
        c['before_n']+=1
        c['before']+=int(before)
    if after is not None:
        c['after_n']+=1
        c['after']+=int(after)
    if before is not None and after is not None:
        c[k+'_n']+=1
        c[k+'_both']+=int(before and after)
        c[k+'_neither']+=int(not(before or after))
        c[k+'_before_only']+=int(before and not after)
        c[k+'_after_only']+=int(after and not before)


def adjacent(m,seq):
    if any(x is None for x in seq):
        return None
    vals=[bool((g.overlaps([m],v)>=.50).any())for v in seq]
    return any(a and b for a,b in zip(vals,vals[1:]))


def main():
    seal,_=lock()
    refs=check()
    audit=io.read(OUT/'supplement.json')
    assert audit['seal']==io.sha(FINAL)
    it=iter(observations(refs))
    aux=iter(packet('R'))
    extra=iter(stream('R'))
    buf={}
    count=0
    total=defaultdict(lambda:defaultdict(Counter))
    field=defaultdict(lambda:defaultdict(list))
    @lru_cache(72)
    def v_masks(t,c):
        if not 0<=t<=2460:
            return None
        p,d=buf[t][c]
        return [g.blob(p['SN']['m'][k],hw)for k in d['idx']['V']]
    for i,r in enumerate(open_rows('R')):
        if i>4:
            buf.pop(i-5)
        while count<min(i+5,2461):
            k,hw,all_models=next(it)
            assert k==count
            buf[k]=all_models
            count+=1
        pd=next(aux) if i%20==0 else None
        for j,cam in enumerate(io.NAMES):
            z=r['views'][j]
            for q in z['pairs']:
                if q['family']=='A' and q['independent']['distinct']:
                    tag=total[cam]['hot_T_distinct']
                    tag.update(n=1,old=int(q['old']),chosen_v=int(q['acted_v']),chosen_r=int(q['acted_r']))
            if not z['add']:
                continue
            p,d=buf[i][j]
            u=next(extra)
            assert (i,j)==(u['i'],u['c'])
            if pd:
                t=pd['views'][j]['T']
            else:
                path=io.fixed(CACHE/(f'{i:04}-{j}.json'),u['ref'])
                a=io.read(path)
                assert a['plan']==seal['plan']
                t=a['T']
            reasons=barrier(p,d,t,hw)
            for v,row in zip(z['add'],u['test'],strict=True):
                assert row['i']==v['i']
                mask=g.blob(p['H']['m'][row['i']-len(p['SN']['m'])],hw)
                match=row['separate'] is not None
                groups=['all','supported' if match else 'unresolved']
                if v['flags']&1:
                    groups.append('small')
                history=[adjacent(mask,[v_masks(i+sign*step,j)for step in (1,2,3,4)])for sign in (-1,1)]
                for k in groups:
                    row0=total[cam][k]
                    field[cam][k].append(mask)
                    outcome='supported' if match else ('no_direct' if row['direct'] is None else reasons[row['direct']])
                    row0.update(n=1)
                    row0[outcome]+=1
                    context(row0,history)
    assert next(it,None) is None and next(aux,None) is None and next(extra,None) is None
    for cam,sets in field.items():
        for kind,regions in sets.items():
            total[cam][kind].update(location(regions))
        target=audit['field']['panel'][cam]
        assert total[cam]['supported']['n']==target['all']['separate']
        assert total[cam]['small']['n']==target['small']['n']
        for key in ('small','all'):
            assert total[cam][key]['supported']==target[key]['separate']
    export(OUT/'context.json',dict(supplement=io.sha(OUT/'supplement.json'),field=total,
                                  historical_counts_used=False,post_score=True))
    print('DSA01-S post-score context complete')


if __name__=='__main__':
    main()
