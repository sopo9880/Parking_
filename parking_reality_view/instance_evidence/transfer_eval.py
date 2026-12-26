"""External photographic positives, pair diagnostics and controlled occlusion. Post-lock only."""
from collections import Counter,defaultdict
import sys
from zipfile import ZipFile
from records import (HOME,ROOT,T80,T85,sha,read,fixed,kit,visible,np,vm,strip_ids)
from lab import public_rows
from rules import ARMS,FUSED,variants
from metrics import add_photo,public_score,ratio
from field_eval import old,parts
import geometry as g

PARKS=('cnr','pk_camera','ndis')


def strip_patch(p,vis):
    return g.Patch(p.x,p.y,p.p*vis[None,p.x:p.r])


def scope(r,refs,hw,ep):
    src,k=r['source'],r['key']
    if src=='epfl' and k in ep:
        return ep[k],None,None
    data=refs.get((src,k))
    if data is None:
        return None,None,None
    box=g.boxes_xyxy(data['items'])
    zone=data['zone']
    keep=g.allowed(box,zone,False)
    masks=[g.polygon(t['segmentation'],hw) for t,ok in zip(data['items'],keep,strict=True) if ok]
    assert all(p.area>0 for p in masks)
    return box[keep],masks,zone


def matrices(p,d,hw,zone,gt,targets,vis=None):
    """Each fused variant is a strict subset of a shared bank. No second location match."""
    idx=d['idx']
    banks={}
    for k in ('SE','X','both'):
        if k=='both':
            b=np.vstack([old.boxes(p[a]) for a in ('SN','H')])
            items=p['SN']['m']+p['H']['m']
        else:
            b=old.boxes(p[k])
            items=p[k]['m']
        biou=g.bb(b,gt)
        miou=None
        if targets is not None:
            pred=[g.blob(m,hw) for m in items]
            if vis is not None:
                pred=[strip_patch(x,vis) for x in pred]
            miou=g.overlaps(pred,targets)
        banks[k]=(g.allowed(b,zone,False),biou,miou)
    for a in ARMS:
        keep,biou,miou=banks[a if a in ('SE','X') else 'both']
        if a in ('SE','X'):
            rows=np.arange(len(keep))
        elif a=='H':
            rows=np.arange(len(p['SN']['b']),len(keep))
        else:
            rows=np.asarray(idx[a],int)
        selected=rows[keep[rows]]
        yield a,selected,biou[selected],None if miou is None else miou[selected]


def relation(grid,i,j,cut):
    left=set(np.flatnonzero(grid[i]>=cut))
    right=set(np.flatnonzero(grid[j]>=cut))
    if left and right:
        return 'two' if len(left|right)>=2 else 'shared'
    return 'one' if left or right else 'none'


def assess_pair(diag,p,d,ids,box,mask):
    trans={int(a):t for t,a in enumerate(ids)}
    cut=set(d['idx']['M'])
    for i,j,codes,hot,why,omit in d['pairs']:
        if i not in trans or j not in trans:
            continue
        u,v=trans[i],trans[j]
        grades={'mask50':relation(mask,u,v,.50),'mask25':relation(mask,u,v,.25),
                'box50':relation(box,u,v,.50)}
        groups=['all','hot' if hot else 'box_only']
        if hot:
            groups.append('hot_'+why)
            if i not in cut or j not in cut:
                groups.append('M_affected')
        if why=='two':
            groups.append('two_supported')
        if omit is not None:
            groups.append('V_affected')
        for group in groups:
            c=diag[group]
            c['n']+=1
            for mode,kind in grades.items():
                c[mode+'_'+kind]+=1
            c['two_by_box_or_mask']+=int('two' in (grades['mask50'],grades['box50']))


def normal_photo(p,d,hw,zone,gt,targets,acc,comparisons,diag):
    small=set()
    edge=set()
    near=[]
    if targets is not None:
        small={i for i,q in enumerate(targets) if q.area<1024}
        edge={i for i,q in enumerate(targets) if min(q.x,q.y,hw[1]-q.r,hw[0]-q.b)<=1}
        near=np.argwhere(np.triu(g.bb(gt,gt,True)>=.10,1)).tolist()
    found={}
    n={}
    for a,ids,box,mask in matrices(p,d,hw,zone,gt,targets):
        n[a]=len(ids)
        found[a]=add_photo(acc[a],len(ids),len(gt),box,mask,small,near,g.match)
        if targets is not None:
            hit=found[a]['mask50']
            acc[a].update(small_hit50=len(hit&small),edge=len(edge),edge_hit50=len(hit&edge))
            if a=='A':
                assess_pair(diag,p,d,ids,box,mask)
    for before,after in [('A','M'),('A','V'),('V','B'),('V','U'),('V','S'),('X','H'),('A','S')]:
        c=comparisons[before+'_'+after]
        diff=n[after]-n[before]
        c.update(added=max(diff,0),removed=max(-diff,0))
        for kind,u in found[before].items():
            v=found[after][kind]
            c[kind+'_gained']+=len(v-u)
            c[kind+'_lost']+=len(u-v)
            if kind=='mask50':
                c['small50_gained']+=len((v-u)&small)
                c['small50_lost']+=len((u-v)&small)
    return found


def controlled(p,d,hw,zone,gt,targets,before,acc):
    """Count eligibility from GT pixels only after both prediction sets are frozen."""
    vis=visible(hw[1])
    remain=[strip_patch(q,vis) for q in targets]
    partial={i for i,(u,v) in enumerate(zip(remain,targets)) if v.area<=4*u.area<=3*v.area}
    none={i for i,t in enumerate(remain) if t.area==0}
    for a,ids,_,mat in matrices(p,d,hw,zone,gt,remain,vis):
        prev=before[a]['mask50']&partial
        hit=set(g.match(mat,.5).values())&partial
        c=acc[a]
        c.update(images=1,truth=len(gt),partial=len(partial),entirely_hidden=len(none),clear_hit=len(prev),
                 partial_hit=len(hit),survive=len(prev&hit),not_retained=len(prev-hit),
                 new_after_cover=len(hit-prev),visible75=len(set(g.match(mat,.75).values())&partial))


def public_eval(locked):
    sys.path.append(str(HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs,photosig
    photos=public_rows()
    photosig(photos[:1818])
    refs=get_refs(photos[:1818])
    ep=old.epfl_labels()
    sub=strip_ids(photos)
    assert sub==locked[1].plan['sub']
    totals=defaultdict(lambda:defaultdict(Counter))
    comparisons=defaultdict(lambda:defaultdict(Counter))
    diag=defaultdict(lambda:defaultdict(Counter))
    for group in ('pool',*PARKS):
        for label in ('all','hot','M_affected','V_affected','two_supported'):
            diag[group][label]['n']=0
    occ=defaultdict(lambda:defaultdict(Counter))
    excluded=Counter()
    before={}
    for i,key,hw,items in parts(locked,'public'):
        r=photos[i]
        name=r['source']
        assert i==key and list(hw[::-1])==r['size']
        gt,targets,zone=scope(r,refs,hw,ep)
        if gt is None:
            excluded[name]+=1
            continue
        p,d=items[0]
        found=normal_photo(p,d,hw,zone,gt,targets,totals[name],comparisons[name],diag[name])
        if i in sub:
            before[i]=found
    for i,key,hw,items in parts(locked,'strips'):
        assert key==sub[i]
        row=photos[key]
        name=row['source']
        gt,targets,zone=scope(row,refs,hw,ep)
        if gt is None:
            excluded['strips']+=1
            continue
        p,d=items[0]
        controlled(p,d,hw,zone,gt,targets,before[key],occ[name])
    for group in (totals,comparisons,diag,occ):
        for name in PARKS:
            for a,c in group[name].items():
                group['pool'][a].update(c)
    scored={k:{a:public_score(v[a]) for a in ARMS} for k,v in totals.items()}
    for name,group in scored.items():
        if name!='epfl':
            for a,r in group.items():
                r['small_rate50']=ratio(r['small_hit50'],r['small'])
                r['edge_rate50']=ratio(r['edge_hit50'],r['edge'])
                z=occ[name][a]
                z['partial_rate']=ratio(z['partial_hit'],z['partial'])
                z['clear_rate']=ratio(z['clear_hit'],z['partial'])
                z['retention']=ratio(z['survive'],z['clear_hit'])
        for key,c in comparisons[name].items():
            a,b=key.split('_')
            for k in ('box','mask'):
                if name=='epfl' and k=='mask':
                    continue
                delta=group[b][k+'50']-group[a][k+'50']
                assert delta==c[k+'50_gained']-c[k+'50_lost']
                if a=='V':
                    c[k+'_net_per_add']=ratio(delta,c['added'])
                if a=='A':
                    c[k+'_lost_fraction']=ratio(c[k+'50_lost'],group[a][k+'50'])
    previous=read(ROOT/'reports/matched-heads/metrics.json')['public']
    for name in (*PARKS,'epfl'):
        for a,oldarm in [('A','SN'),('SE','SE')]:
            for key,v in previous[name][oldarm].items():
                assert scored[name][a][key]==v,(name,a,key)
    return dict(photos=scored,shifts=comparisons,pairs=diag,controlled=occ,unscored=excluded)


def kt_ref():
    track=fixed(T85.parent/'label.zip','6ad1fa0125e3cddcbe4d182e41cd12a854a11b0c733b26c706595f6db5c254e0')
    single=fixed(T80.parent/'data_object_label_2.zip','4efc76220d867e1c31bb980bbf8cbc02599f02a9cb4350effa98dbb04aaed880')
    with ZipFile(track) as t,ZipFile(single) as s:
        for p in kit():
            if p.parent==T85:
                seq,step=p.stem.split('-')
                lines=t.read('training/label_02/'+seq+'.txt').decode().splitlines()
                objs=[a[2:] for a in map(str.split,lines) if a and int(a[0])==int(step)]
                name='tracking'
            else:
                lines=s.read('training/label_2/'+p.stem+'.txt').decode().splitlines()
                objs=[a for a in map(str.split,lines) if a]
                name='object'
            objs=[v for v in objs if v[0] in ('Car','Van')]
            boxes=np.array([v[4:8] for v in objs],float).reshape(-1,4)
            yield name,boxes,[int(v[2])for v in objs],[float(v[1])>0 for v in objs]


def road_eval(locked):
    assert [sha(p) for p in kit()]==locked[1].plan['road']
    totals=defaultdict(lambda:defaultdict(Counter))
    for (name,gt,occ,edge),(_,_,hw,items) in zip(kt_ref(),parts(locked,'road'),strict=True):
        p,d=items[0]
        for a,row in variants(p,d['idx']).items():
            c=totals[name][a]
            hit=set(g.match(g.bb(old.boxes(row),gt),.5).values())
            c.update(images=1,targets=len(gt),hits=len(hit))
            for i,level in enumerate(occ):
                for cat in ('occ_'+str(level),'truncated' if edge[i] else 'whole',
                            'part_or_cut' if edge[i] or level in (1,2) else 'rest'):
                    c[cat]+=1
                    c[cat+'_hit']+=int(i in hit)
    return totals
