"""Secondary analyses only. Compare anchors in the same image, never across cameras or times."""
from collections import Counter,defaultdict
import sys
import supply as io
from supply import np,OUT,sha,read,vm
from compare import g,bank,sets
from evaluate_pd import export
from panel_eval import boxes
from stages import references,scope,relation
from verify_pd import preflight
import score as older


def blocked(delta,width=12):
    parts=[delta[i:i+width]for i in range(0,len(delta),width)]
    s=[q.sum()for q in parts]
    omitted=[(delta.sum()-v)/(len(delta)-len(a)) for v,a in zip(s,parts,strict=True)]
    return dict(blocks=len(s),last_n=len(parts[-1]),improved=sum(z<0 for z in s),same=sum(z==0 for z in s),
                worse=sum(z>0 for z in s),effect=delta.mean(),omit_low=min(omitted),omit_high=max(omitted))


def field(refs,data):
    saved=defaultdict(list)
    for i,_,_,views in io.rows('R',refs):
        for j,(p,d,x,_) in enumerate(views):
            for k,q in sets(p,d,x).items():
                saved[(j,k)].append(len(q['b']))
    truth=older.historical()[0]
    summary={}
    for comp in ('AR','MR','VR','RJ','SK','NT'):
        left,right=comp
        by={}
        for j,key in enumerate(io.NAMES):
            improve=np.abs(saved[j,right]-truth[:,j])-np.abs(saved[j,left]-truth[:,j])
            assert improve.sum()==data['field']['paired'][comp][key]['effect']
            by[key]=blocked(improve)
        summary[comp]=by
    return summary


def pairs(x,blob,allowed,gt,out):
    for a,b,q,sec,st in x['result']['extra']:
        if not allowed[a]:
            continue
        if b is None or not allowed[b]:
            out['no_in_scope_partner']['n']+=1
            continue
        c=out['high' if q>=.50 else 'low']
        g0=relation(g.overlaps([blob[a],blob[b]],gt),0,1,.50)
        c.update(n=1,two=int(st==2),one=int(st==1),unclear=int(not st),
                 same_pixels=int(sec>.60),both_support=int(sec>.60 and st==1),
                 two_separate=int(sec<=.10 and st==2))
        c['label_'+g0]+=1
        if sec>.60 and st==1:
            c['support_'+g0]+=1
        if sec<=.10 and st==2:
            c['separate_'+g0]+=1


def additional(p,d,x,hw,gt,zone,per,out):
    bags=bank(p,x['T'])
    blob=[g.blob(t,hw)for t in bags['m']]
    allowed=g.allowed(boxes(bags),zone,False)
    mat=g.overlaps(blob,gt)
    pairs(x,blob,allowed,gt,out)
    for code in ('RJ','SK'):
        group=per[code]
        orig=d['idx']['S'] if code=='SK' else x['result']['idx']['R']
        old=[k for k in orig if allowed[k]]
        now=[k for k in x['result']['idx'][code[1]] if allowed[k]]
        assert now[:len(old)]==old
        before=set(g.match(mat[old],.5).values())
        after=g.match(mat[now],.5)
        for pos in range(len(old),len(now)):
            group['issued']+=1
            if pos not in after:
                group['not_assigned']+=1
            elif after[pos] in before:
                group['reassigned']+=1
            else:
                group['new_reference']+=1
                group['new_small']+=int(gt[after[pos]].area<1024)


def public(refs,k,rows,meta,report):
    per=defaultdict(Counter)
    conflicts=defaultdict(Counter)
    for _,key,hw,batch in io.rows(k,refs):
        p,d,x,_=batch[0]
        _,gt,zone=scope(rows[key],meta,hw,{})
        if gt is None:
            continue
        additional(p,d,x,hw,gt,zone,per,conflicts)
    for label,c in per.items():
        assert c['issued']==report['shifts']['pool'][label]['added']
        assert c['issued']==c['new_reference']+c['reassigned']+c['not_assigned']
    if k=='public':
        assert conflicts['high']['n']+conflicts['no_in_scope_partner']['n']>=46
        assert sum(q['n']for q in conflicts.values())==11557
    return dict(added=per,box_comparator=conflicts)


def main():
    m=preflight()
    refs=io.parents()
    sys.path.append(str(io.HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    rows=io.public_rows()[:1818]
    before=get_refs(rows)
    new=read(io.FRESH)['images']
    data=dict(metrics=sha(OUT/'metrics.json'),pre=sha(io.HERE/'extra_plan.md'),
              field=field(refs,m),public=public(refs,'public',rows,before,m['public']['public']),
              new=public(refs,'new',new,references(new),m['public']['new']))
    export(OUT/'contrasts.json',data)
    print('Time and pair controls passed')


if __name__=='__main__':
    main()
