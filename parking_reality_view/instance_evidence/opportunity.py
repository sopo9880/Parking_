"""Mechanism checks. Never update selected paths, thresholds, masks or counts from these data."""
from collections import Counter,defaultdict
import sys
from records import after_lock,HOME,CACHE,R,NAMES,np,read,sha,vm
from lab import public_rows
from field_eval import parts,old
from transfer_eval import matrices,scope,g,PARKS,relation
from edge_score import guarded
from evaluate_ive import export


def deposit(c,base,mat,visible,new,selected,support,small):
    """Partition missing annotated objects, without assuming that proposals could all be used together."""
    for name,ix in (('all',set(range(mat.shape[1]))),('small',small)):
        d=c[name]
        missing=ix-base
        d['total']+=len(ix)
        d['missing_V']+=len(missing)
        d['retained_V']+=len(ix&base&new)
        d['lost']+=len((ix&base)-new)
        for i in missing:
            hits=[int(visible[j]) for j in np.where(mat[:,i]>=.50)[0]]
            if i in new:
                d['recovered']+=1
            elif not hits:
                d['no_H_mask50']+=1
            elif any(k in selected for k in hits):
                d['shared_assignment']+=1
            elif any(support.get(k,0) for k in hits):
                d['pixel_conflict']+=1
            else:
                d['outside_cues']+=1


def box_only(stats,p,d,hw,scored=None):
    """Post hoc, never a policy. Examine B additions whose box passed despite mask overlap.

    Among in-scope B detections, compare each addition with its closest V mask.
    Matching and joint availability against independent annotations are different tests.
    """
    all_ids=d['idx']
    if scored is None:
        ids=all_ids['B']
    else:
        ids,mat=scored
    base=set(all_ids['V'])
    selected=set(all_ids['S'])
    old=[i for i,k in enumerate(ids) if k in base]
    new=[i for i,k in enumerate(ids) if k not in base]
    if not new:
        return
    store=p['SN']['m']+p['H']['m']
    pix=[g.blob(store[i],hw) for i in ids]
    sim=g.overlaps([pix[j] for j in new],[pix[j] for j in old])
    if scored is None:
        # Second calculation for the real panel additions on the full grid.
        # No index correspondence between the two networks is assumed.
        def indices(k):
            tile=store[k]
            x,y,w,h,_=tile
            if not w or not h:
                return np.empty(0,dtype=int)
            yy,xx=np.nonzero(vm.unpack(tile))
            return (y+yy.astype(np.int64))*hw[1]+x+xx
        ref=[indices(i) for i in ids]
        for row,i in enumerate(new):
            a=np.zeros(hw[0]*hw[1],dtype=bool)
            a[ref[i]]=True
            for col,j in enumerate(old):
                same=int(np.count_nonzero(a[ref[j]]))
                either=len(ref[i])+len(ref[j])-same
                assert abs(sim[row,col]-same/max(either,1))<1e-10
                stats['all']['intersections_checked']+=1
    codes=dict(d['cues'])
    if scored is not None:
        hit=g.match(mat,.50)
        seen=set(g.match(mat[old],.50).values())
    for t,i in enumerate(new):
        j=old[int(np.argmax(sim[t]))] if old else None
        ov=float(sim[t].max(initial=0))
        which=('empty' if not pix[i].area else 'gt60' if ov>.60 else '50_to_60' if ov>=.50
               else '25_to_50' if ov>=.25 else 'below25')
        for tier in ('all',which):
            bucket=stats[tier]
            bucket.update(n=1,in_S=int(ids[i] in selected),small_cue=int(bool(codes[ids[i]]&1)),
                          edge_cue=int(bool(codes[ids[i]]&2)),neighbor_cue=int(bool(codes[ids[i]]&4)))
            if scored is not None:
                bucket['assigned']+=int(i in hit)
                bucket['assigned_new_target']+=int(i in hit and hit[i] not in seen)
                grade=relation(mat,i,j,.5) if j is not None else 'no_in_scope_neighbor'
                bucket[grade]+=1


def analyze_public(locked,report):
    sys.path.append(str(HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    rows=public_rows()
    ref=get_refs(rows[:1818])
    out=defaultdict(lambda:defaultdict(Counter))
    per=defaultdict(Counter)
    bycue=defaultdict(Counter)
    bybox=defaultdict(Counter)
    for i,_,hw,items in parts(locked,'public'):
        r=rows[i]
        gt,m,z=scope(r,ref,hw,{})
        if m is None:
            continue
        name=r['source']
        p,d=items[0]
        data={a:(idx,mat) for a,idx,_,mat in matrices(p,d,hw,z,gt,m) if a in ('V','H','S','B')}
        box_only(bybox,p,d,hw,data['B'])
        v=set(g.match(data['V'][1],.50).values())
        matches=g.match(data['S'][1],.50)
        s=set(matches.values())
        small={j for j,q in enumerate(m) if q.area<1024}
        cues=dict(d['cues'])
        new=set(d['idx']['S'])-set(d['idx']['V'])
        for group in (name,'pool'):
            deposit(out[group],v,data['H'][1],data['H'][0],s,new,cues,small)
        c=per[ref[(name,r['key'])]['condition']]
        c.update(n=1,gt=len(m),small=len(small),v=len(v),s=len(s),small_v=len(v&small),small_s=len(s&small))
        for j,k in enumerate(data['S'][0]):
            if k in new:
                b=bycue[str(cues[k])]
                b.update(issued=1,assigned=int(j in matches),
                         new_target=int(j in matches and matches[j] not in v),
                         new_small=int(j in matches and matches[j] not in v and matches[j] in small))
    for dataset,groups in out.items():
        for key,counts in groups.items():
            attr='mask50' if key=='all' else 'small_hit50'
            compare=report['public']['photos'][dataset]
            assert counts['total']-counts['missing_V']==compare['V'][attr]
            assert counts['retained_V']+counts['recovered']==compare['S'][attr]
            assert counts['missing_V']==sum(counts[k] for k in
                       ('recovered','no_H_mask50','shared_assignment','pixel_conflict','outside_cues'))
    assert sum(v['issued']for v in bycue.values())==report['public']['shifts']['pool']['V_S']['added']
    assert bybox['all']['n']==report['public']['shifts']['pool']['V_B']['added']
    return dict(loss_partition=out,condition=per,accepted_cues=bycue,box_public=bybox)


def analyze_site(locked,report):
    y=old.historical()[0].astype(int).tolist()
    out=defaultdict(lambda:defaultdict(Counter))
    bybox=defaultdict(lambda:defaultdict(Counter))
    for _,key,hw,items in parts(locked,'R'):
        if key%20:
            continue
        for j,(p,d) in enumerate(items):
            n=y[key//20][j]
            box_only(bybox[NAMES[j]],p,d,hw)
            for left,right in [('A','V'),('V','S'),('A','M'),('V','U')]:
                a,b=(len(d['idx'][arm]) for arm in (left,right))
                delta=b-a
                c=out[NAMES[j]][left+'_'+right]
                c.update(times=1,decision_frames=int(delta!=0),interventions=abs(delta),
                         before_low=int(a<n),before_high=int(a>n),after_low=int(b<n),after_high=int(b>n),
                         better=int(abs(b-n)<abs(a-n)),worse=int(abs(b-n)>abs(a-n)),
                         gave_exact=int(a!=n and b==n),broke_exact=int(a==n and b!=n))
                useful=min(abs(delta),abs(n-a)) if (n-a)*delta>0 else 0
                c['toward_record']+=useful
                c['away_from_record']+=abs(delta)-useful
    for name in NAMES:
        assert bybox[name]['all']['n']==report['field']['R']['paired']['V_B'][name]['added']
    return dict(field_support=out,box_field=bybox)


def main():
    locked=after_lock()
    guarded()
    report=read(R/'metrics.json')
    result=dict(metrics_sha256=sha(R/'metrics.json'),**analyze_public(locked,report),
                **analyze_site(locked,report))
    export(R/'opportunity.json',result)
    print('Mechanism checks agree with primary counts and mask matching')


if __name__=='__main__':
    main()
