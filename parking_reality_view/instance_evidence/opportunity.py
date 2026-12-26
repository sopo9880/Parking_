"""Mechanism checks. Never update selected paths, thresholds, masks or counts from these data."""
from collections import Counter,defaultdict
import sys
from records import after_lock,HOME,CACHE,R,NAMES,np,read,sha
from lab import public_rows
from field_eval import parts,old
from transfer_eval import matrices,scope,g,PARKS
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


def analyze_public(locked,report):
    sys.path.append(str(HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    rows=public_rows()
    ref=get_refs(rows[:1818])
    out=defaultdict(lambda:defaultdict(Counter))
    per=defaultdict(Counter)
    bycue=defaultdict(Counter)
    for i,_,hw,items in parts(locked,'public'):
        r=rows[i]
        gt,m,z=scope(r,ref,hw,{})
        if m is None:
            continue
        name=r['source']
        p,d=items[0]
        data={a:(idx,mat) for a,idx,_,mat in matrices(p,d,hw,z,gt,m) if a in ('V','H','S')}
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
    return dict(loss_partition=out,condition=per,accepted_cues=bycue)


def analyze_site(locked):
    y=old.historical()[0].astype(int).tolist()
    out=defaultdict(lambda:defaultdict(Counter))
    for _,key,hw,items in parts(locked,'R'):
        if key%20:
            continue
        for j,(p,d) in enumerate(items):
            n=y[key//20][j]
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
    return out


def main():
    locked=after_lock()
    guarded()
    report=read(R/'metrics.json')
    result=dict(metrics_sha256=sha(R/'metrics.json'),**analyze_public(locked,report),
                field_support=analyze_site(locked))
    export(R/'opportunity.json',result)
    print('Mechanism checks agree with primary counts and mask matching')


if __name__=='__main__':
    main()
