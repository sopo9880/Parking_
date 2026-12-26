"""Aggregate observer bottlenecks on annotated public photos. These functions never generate detections."""
from collections import Counter,defaultdict
import sys
import supply as io
from supply import np,vm,decode
from compare import g,sets,ARMS
from transfer_eval import (scope,relation,strip_patch,kt_ref,PARKS)
from edge_score import clipped,references
from metrics import add_photo,public_score,ratio
from panel_eval import boxes

BEFORE=('A','M','V','S','H')
TRANSITIONS=('AR','MR','RJ','SK','NT')


def diag_bins(acc,target,final,mat,bf,bank):
    """Independent feasibility at each stage, never a claim about the same proposal ID."""
    gt=np.asarray(target,float).reshape(-1,4)
    if not len(gt):
        return
    proposals=decode(bank['rpn'],5).astype(float)
    pre=decode(bank['raw']).astype(float)
    near=g.bb(proposals[:,:4],gt)>=.50
    qualified=near & (proposals[:,4]>.25)[:,None]
    flags=(near.any(0),qualified.any(0),(g.bb(pre,gt)>=.50).any(0),
           (bf>=.50).any(0),(mat>=.50).any(0))
    for i in range(len(gt)):
        a,b,c,box,m=(bool(x[i])for x in flags)
        stage=('matched' if i in final else 'assignment' if m else 'mask_shape' if box
               else 'output_filter' if c else 'regression' if b else 'class_score' if a else 'proposal')
        acc['n']+=1
        acc[stage]+=1
        acc.update(reachable_rpn=int(a),rpn_with_score=int(b),regressed=int(c),
                   final_box_any=int(box),final_mask_any=int(m),
                   reached_without_close_proposal=int(not a and i in final))


def diagnosis(total,kind,targets,packs,mats,hits):
    # Tight rectangle of remaining annotated pixels. Empty targets cannot enter a slice.
    if not targets:
        return
    ids=sorted(targets)
    bounds=[targets[i] for i in ids]
    for a in ('N','T'):
        h={j for j,i in enumerate(ids) if i in hits[a]}
        diag_bins(total[kind][a],bounds,h,mats[a][1][:,ids],mats[a][0][:,ids],packs[a])
    for x,y in ('HT','NT','ST','RJ','SK'):
        c=total[kind][x+y]
        s=set(ids)
        c.update(n=len(s),both=len(s&hits[x]&hits[y]),left_only=len((s&hits[x])-hits[y]),
                 right_only=len((s&hits[y])-hits[x]),neither=len(s-hits[x]-hits[y]))


def pair_audit(diag,item,usable,bb,mm):
    ids={k:j for j,k in enumerate(usable)}
    for i,j,st,redo,drop in item['result']['representatives']:
        if i not in ids or j not in ids:
            continue
        a,b=ids[i],ids[j]
        by=relation(mm,a,b,.50)
        rect=relation(bb,a,b,.50)
        for key,ok in [('hot',True),('dropped',drop is not None),('one',st==1),('two',st==2),
                       ('neither',st==0),('again',redo)]:
            if ok:
                c=diag[key]
                c.update(n=1,two_possible=int('two' in (rect,by)))
                c[by]+=1


def aligned(packs,hw,zone,gt,obj,vis=None,off=0):
    pred={}
    for a,s in packs.items():
        xy=boxes(s)
        valid=np.flatnonzero(g.allowed(xy,zone,False))
        xy=xy[valid].copy()
        m=[g.blob(s['m'][i],hw)for i in valid]
        if off:
            xy[:,[1,3]]+=off
            m=[g.Patch(z.x,z.y+off,z.p)for z in m]
        if vis is not None:
            m=[strip_patch(z,vis)for z in m]
        pred[a]=(valid,g.bb(xy,gt),g.overlaps(m,obj),xy)
    return pred


def photo(acc,pairs,transition,by_stage,packs,item,hw,zone,gt,obj):
    small={i for i,q in enumerate(obj)if q.area<1024}
    near=np.argwhere(np.triu(g.bb(gt,gt,True)>=.10,1)).tolist()
    got={}
    n={}
    stage={}
    for a,(valid,bb,mask,xy) in aligned(packs,hw,zone,gt,obj).items():
        c=acc[a]
        result=add_photo(c,len(valid),len(gt),bb,mask,small,near,g.match)
        got[a]=result['mask50']
        n[a]=len(valid)
        c.update(small_hit50=len(got[a]&small))
        if a=='A':
            pair_audit(pairs,item,valid,bb,mask)
        if a in ('N','T'):
            stage[a]=(bb,mask)
    for k in TRANSITIONS:
        l,r=k
        c=transition[k]
        c.update(added=max(0,n[r]-n[l]),removed=max(0,n[l]-n[r]),
                 gained=len(got[r]-got[l]),lost=len(got[l]-got[r]),
                 small_gained=len((got[r]-got[l])&small),small_lost=len((got[l]-got[r])&small))
    diagnosis(by_stage,'small',{i:gt[i] for i in small},packs,stage,got)
    diagnosis(by_stage,'others',{i:gt[i] for i in set(range(len(gt)))-small},packs,stage,got)
    return got


def clip_stats(acc,stages,packs,hw,box,orig,region,kind,previous):
    cut=kind=='cut'
    y,r=region if cut else (0,0)
    off=y if cut else 0
    vis=None if cut else io.ive.visible(hw[1])
    crop=[clipped(p,y,r) if cut else strip_patch(p,vis)for p in orig]
    partial={i for i,(a,b)in enumerate(zip(orig,crop)) if a.area<=4*b.area<=3*a.area}
    rect={}
    for i in partial:
        p=crop[i]
        v,u=np.nonzero(p.p)
        rect[i]=[p.x+u.min(),p.y+v.min()-off,p.x+u.max()+1,p.y+v.max()+1-off]
    bounds=np.array(list(rect.values()),float).reshape(-1,4)
    got={}
    stage={}
    for a,(_,_,mat,xy) in aligned(packs,hw,None if cut else region,box,crop,vis,off).items():
        q=set(g.match(mat,.5).values())
        got[a]=q
        hit=q&partial
        pre=previous[a]&partial
        c=acc[a]
        c.update(images=1,truth=len(orig),partial=len(partial),post50=len(hit),pre50=len(pre),
                 kept50=len(pre&hit),gain50=len(hit-pre),loss50=len(pre-hit),
                 post75=len(set(g.match(mat,.75).values())&partial))
        if a in ('T','N'):
            xy[:,[1,3]]-=off
            full=np.zeros_like(mat)
            full[:,list(rect)]=g.bb(xy,bounds)
            stage[a]=(full,mat)
    diagnosis(stages,kind,rect,packs,stage,got)


def groups():
    return defaultdict(lambda:defaultdict(Counter))


def merged(t):
    out=defaultdict(Counter)
    for rows in t.values():
        for k,v in rows.items():
            out[k].update(v)
    return out


def scored(t):
    return {a:dict(public_score(c),small_rate50=ratio(c['small_hit50'],c['small']))for a,c in t.items()}


def validate_stage(t):
    for groups in t.values():
        for a in ('N','T'):
            c=groups[a]
            assert sum(c[k] for k in ('matched','assignment','mask_shape','output_filter','regression',
                                       'class_score','proposal'))==c['n']
            assert c['matched']+c['assignment']==c['final_mask_any']
        for a in ('HT','NT','ST','RJ','SK'):
            assert groups[a]['n']==sum(groups[a][k]for k in ('both','left_only','right_only','neither'))


def public(refs,kind,older):
    assert kind in ('public','whole','new')
    sys.path.append(str(io.HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    photos={'public':lambda:io.public_rows()[:1818],'whole':io.inventory,
            'new':lambda:io.read(io.FRESH)['images']}[kind]()
    labels=get_refs(photos) if kind=='public' else references(photos)
    seen,pair,trans,stages,cover=[groups()for _ in range(5)]
    previous={}
    excl=Counter()
    for i,key,hw,batch in io.rows(kind,refs):
        assert i==key and len(batch)==1
        r=photos[key]
        name=r['source']
        box,orig,zone=scope(r,labels,hw,{})
        if box is None:
            excl[kind]+=1
            continue
        p,d,x,_=batch[0]
        packs=sets(p,d,x)
        matched=photo(seen[name],pair[name],trans[name],stages,packs,x,hw,zone,box,orig)
        if kind=='whole':
            # Match full and cut using all detections, as in the earlier edge protocol.
            raw=aligned(packs,hw,None,box,orig)
            matched={a:set(g.match(data[2],.50).values())for a,data in raw.items()}
        previous[key]=matched
    if kind!='new':
        second='cut' if kind=='whole' else 'strips'
        for i,key,hw,batch in io.rows(second,refs):
            r=photos[key]
            box,orig,zone=scope(r,labels,(720,1280) if second=='cut' else hw,{})
            if box is None:
                excl[second]+=1
                continue
            p,d,x,_=batch[0]
            clip_stats(cover[r['source']],stages,sets(p,d,x),hw,box,orig,
                       r['crop'] if second=='cut' else zone,second,previous[key])
    for coll in (seen,pair,trans,cover):
        if coll:
            coll['pool']=merged(coll)
    score={s:scored(q)for s,q in seen.items()}
    for name,series in trans.items():
        for (l,b),c in series.items():
            assert c['gained']-c['lost']==score[name][b]['mask50']-score[name][l]['mask50']
            if l in ('R','S'):
                c['yield_per_added']=ratio(c['gained']-c['lost'],c['added'])
            c['lost_fraction']=ratio(c['lost'],score[name][l]['mask50'])
    if kind!='new':
        full=older['public']['photos'] if kind=='public' else older['extra']['whole']
        challenge=older['public']['controlled'] if kind=='public' else older['extra']['camera_boundary']
        for name in score:
            for a in BEFORE:
                ref=full[name][a]
                for k,n in score[name][a].items():
                    # IVE01 edge tables stored both integers but not this derived rate.
                    value=ratio(ref['small_hit50'],ref['small']) if k=='small_rate50' else ref[k]
                    assert n==value,(name,k,n,value)
                target=challenge[name][a]
                mapping=({'post50':'partial_hit','pre50':'clear_hit','post75':'visible75','kept50':'survive'}
                         if kind=='public' else {})
                for k in ('partial','post50','pre50','post75','kept50'):
                    assert cover[name][a][k]==target[mapping.get(k,k)],(name,a,k)
    validate_stage(stages)
    for a in ('N','T'):
        assert stages['small'][a]['matched']==score['pool'][a]['small_hit50']
        if kind!='new':
            assert stages[second][a]['matched']==cover['pool'][a]['post50']
    return dict(original=score,pairs=pair,shifts=trans,stages=stages,cover=cover,unscored=excl)


def road(refs,older):
    t=groups()
    for (name,gt,occ,cut),(_,_,hw,batch) in zip(kt_ref(),io.rows('road',refs),strict=True):
        p,d,x,_=batch[0]
        for a,z in sets(p,d,x).items():
            hit=set(g.match(g.bb(boxes(z),gt),.50).values())
            c=t[name][a]
            c.update(images=1,targets=len(gt),hits=len(hit))
            for i,level in enumerate(occ):
                for group in ('occ_'+str(level),'truncated' if cut[i] else 'whole',
                              'part_or_cut' if cut[i] or level in (1,2) else 'rest'):
                    c[group]+=1
                    c[group+'_hit']+=int(i in hit)
    for name in t:
        for a in BEFORE:
            assert t[name][a]==older['road'][name][a]
    return t
