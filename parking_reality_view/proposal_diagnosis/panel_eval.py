"""Field and fixed-position development diagnostics, only invoked after all sources are sealed."""
from collections import Counter,defaultdict
import sys
import supply as io
from supply import vm,np,ROOT,NAMES,decode
from compare import g,sets,ARMS
import field_eval as prior
from metrics import paired,timing,site

boxes=prior.old.boxes


def composition(c,state,replay):
    c.update(n=1,one=int(state==1),two=int(state==2),unclear=int(state==0),
             independent_one_and_overlap=int(state==1 and replay),second_overlap=int(replay))


def recheck(c,p,d,x,hw):
    original=boxes(p['SN'])
    a=boxes(p['SE'])
    same=list(g.match(g.bb(a,original),.50).values())
    extra=sorted(set(range(len(original)))-set(same))
    iou=g.bb(original[extra],original[same])
    cov=g.bb(original[extra],original[same],True)
    ids={(i,j):(state,again,drop)for i,j,state,again,drop in x['result']['representatives']}
    for q,k in enumerate(extra):
        eligible=np.flatnonzero(cov[q]>=.75)
        if not len(eligible):
            continue
        best=max(eligible,key=lambda i:iou[q,i])
        other=same[best]
        edge=tuple(sorted((k,other)))
        if not (iou[q,best]<=.60 and edge in ids and p['SN']['b'][k][5]==p['SN']['b'][other][5]):
            continue
        st,redo,discard=ids[edge]
        t=c['old_overlaps']
        composition(t,st,redo)
        removed=not set(edge)<=set(d['idx']['V'])
        t.update(now_removed=int(discard is not None),previously_removed=int(removed),
                 both_removed=int(removed and discard is not None),
                 same_representative=int(removed and discard is not None and discard not in d['idx']['V']))
    for _,_,st,redo,drop in ids.values():
        composition(c['all_hot'],st,redo)
        c['all_hot']['removed']+=int(drop is not None)
    for ix,ref,ov,ov2,st in x['result']['extra']:
        if ref is None:
            c['no_reference']['n']+=1
            continue
        q=c['B_high' if ov>=.50 else 'B_lower']
        composition(q,st,ov2>.60)
        q['conditional_ge50']+=int(ov2>=.50)
        q['conditional_le10']+=int(ov2<=.10)
        q['two_and_separate']+=int(st==2 and ov2<=.10)
    for left,right in [('R','J'),('S','K')]:
        seq=x['result']['idx']
        added=set(seq[right])-set(seq[left] if left in seq else d['idx'][left])
        q=c[right]
        q['times_with_add']+=int(bool(added))
        q['added']+=len(added)
        off=len(p['SN']['b'])+len(p['H']['b'])
        for k in added:
            x0,y0,x1,y1,*_=x['T']['b'][k-off]
            size=int(vm.unpack(x['T']['m'][k-off]).sum())
            scale=960/max(hw)
            q['small']+=int(0<size*scale**2<1024)
            q['edge']+=int(min(x0,y0,hw[1]-x1,hw[0]-y1)*scale<=2)


def probe(out,state,i,arms,x):
    kernel,anchor,hist=state
    parent=hist[i]['D']
    assert hist[i]['grid']==i*20
    for a in ARMS:
        b=arms[a]['b']
        w=kernel.distinct(anchor,parent,b,b,[(j,j)for j in range(len(b))])
        c=out[a]
        c.update(n=1,small=int(w['full']),large=int(w['parent']),both=int(w['pair']))
        if a in ('N','T'):
            b=decode(x[a]['rpn'],5)
            reg=decode(x[a]['raw'])
            ref=np.array([anchor[:4]])
            for name,vs in [('rpn',b[:,:4]),('qualified',b[b[:,4]>.25,:4]),('pre_nms',reg)]:
                vals=g.bb(vs,ref)
                c[name+'_35']+=int(np.any(vals>=.35))
                c[name+'_50']+=int(np.any(vals>=.50))


def run(refs,older):
    state=prior.tww_data()
    data={a:[] for a in ARMS}
    clock=defaultdict(list)
    tww=defaultdict(Counter)
    cases=defaultdict(lambda:defaultdict(Counter))
    for i,key,hw,batch in io.rows('R',refs):
        assert key==i*20 and len(batch)==3
        packs=[]
        for name,(p,d,x,_) in zip(NAMES,batch,strict=True):
            arms=sets(p,d,x)
            packs.append(arms)
            recheck(cases[name],p,d,x,hw)
            if name==NAMES[0] and i>=72:
                probe(tww,state,i,arms,x)
        for k in ARMS:
            data[k].append([len(r[k]['b'])for r in packs])
        for model in ('N','T'):
            clock[model].append(sum(v[2][model]['ms'][0] for v in batch))
        clock['conditional'].append(sum(v[2]['T']['ms'][2] for v in batch))
        clock['mask_decisions'].append(sum(v[2]['ms'] for v in batch))
        clock['aux_T'].append(sum(clock[k][-1]for k in ['T','conditional','mask_decisions']))
    y,_,base=prior.old.historical()
    series={k:np.array(a)for k,a in data.items()}
    series['D']=base['prior_D']
    scores={k:site(a,y,NAMES)for k,a in series.items()}
    for arm in ('A','V','M','H','S'):
        assert scores[arm]==older['field']['R']['scores'][arm]
        q=older['field']['tww52'][arm]
        assert [tww[arm][k]for k in ('n','small','large','both')]==list(map(q.get,['frames','small','large','both_positions']))
    assert scores['D']==older['field']['prior_D']
    assert cases['bottom_left']['old_overlaps']['n']==78 and cases['top_left']['B_high']['n']==117
    shifts={}
    for a,b in ('AR','VR','MR','RJ','SK','NT'):
        shifts[a+b]={name:paired(series[a][:,j],series[b][:,j],y[:,j])for j,name in enumerate(NAMES)}
    return dict(site=scores,paired=shifts,disagreements=cases,tww52=tww,timing={k:timing(v)for k,v in clock.items()})


def point_eval(refs,older):
    sys.path.insert(0,str(ROOT/'overlap_evidence'))
    import points
    table=points.references()
    cam={p:int(c)-1 for c,q in table.items() for p in q['all']}
    rows=[r for r in vm.source('site')[1] if r['review_key']]
    lookup={str(rows[i]['key']):b for i,_,_,b in io.rows('points',refs)}
    assert len(lookup)==42
    out=defaultdict(lambda:defaultdict(Counter))
    for point,frame,_,_,label,*_ in points.evaluations(points.archive()):
        if label!='OCCUPIED':
            continue
        j=cam[point]
        p,d,x,_=lookup[str(frame)][j]
        for a,pack in sets(p,d,x).items():
            norm=(boxes(pack)/[864,486,864,486]).tolist()
            for scope in ('all',NAMES[j]):
                out[scope][a]['positive']+=1
            for px in (12,20,30):
                hits,_=points.assignments(norm,table[str(j+1)]['points'],'bottom'+str(px))
                for scope in ('all',NAMES[j]):
                    out[scope][a]['near'+str(px)]+=int(point in hits)
    for a in ('A','M','V','S','H'):
        assert out['all'][a]==older['position']['all'][a]
    return out
