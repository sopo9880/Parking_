from context_io import *
def main():
    assert sha(PRE.read_bytes())=='e27ed725d0b68621858b794a7096809a341e6a299c5c45c3fbdce6a7b04ddb51'
    C.mkdir(exist_ok=True);F,old=inputs();prior=json.loads(PRE.read_bytes());plan={};receipt={}
    for g in F:
        prev=[a for a in old if a['source']==g];exclude={r['key'] for r in prev};px={r['pixel'] for r in prev};used=set()
        for t in prior[g]:exclude.update(t['id']);px.update(t['pixel'])
        cutoff=sorted({tuple(r['date']) for r in prev})[14];ims=all_images(g);byid={r['id']:r for r in ims};pairs=[(a,b) for a,b in zip(ims,ims[1:]) if a['date']==b['date'] and tuple(a['date'])>cutoff and 180<=at(b)-at(a)<=900 and a['id'] not in exclude and b['id'] not in exclude]
        ids={r['id'] for pair in pairs for r in pair};ref,seal=data_for(g,[(None,0,str(k),1) for k in ids],'spots');cl={int(k):classes(record) for k,record in ref.items()};pool=defaultdict(list);agg=Counter(eligible_pairs=len(pairs))
        for a,b in pairs:
            ia,ib=a['id'],b['id'];d=tuple(a['date']);ca,cb=cl[ia],cl[ib];common=ca.keys()&cb.keys()
            pos=[q for q in common if ca[q]==0 and cb[q]==1];stable=[q for q in common if ca[q]==cb[q]==0];agg.update(dict(common=len(common),only_first=len(ca)-len(common),only_last=len(cb)-len(common),events=len(pos),stable=len(stable)))
            if not pos:continue
            event=min(pos,key=lambda q:ident(g,ia,ib,q));ctrl=pick_control(event,stable,lambda q:ident(g,ia,ib,q));pool[d].append((ident(g,ia,ib),ia,ib,event,ctrl));agg['event_pairs']+=1
        for d in pool:pool[d].sort(reverse=True)
        order=sorted(pool,key=lambda d:ident(g,d));selected=[];days=set()
        for _ in range(5):
            for d in order:
                if len(selected)>=72:break
                while pool[d]:
                    key,ia,ib,q,s=pool[d].pop()
                    if ia in used or ib in used:continue
                    ha,pa,_=read(byid[ia]);hb,pb,_=read(byid[ib])
                    if pa==pb or pa in px or pb in px:continue
                    selected.append(dict(id=[ia,ib],day=d,gap=at(byid[ib])-at(byid[ia]),sha=[ha,hb],pixel=[pa,pb],event=rois(q),control=rois(s) if s else None))
                    used.update([ia,ib]);px.update([pa,pb]);days.add(d);break
            if len(selected)>=72:break
        agg['dates']=len(days);agg['selected']=len(selected);agg['with_controls']=sum(v['control'] is not None for v in selected);agg['distinct_event_locations']=len({tuple(v['event']) for v in selected});plan[g]=selected;receipt[g]=dict(agg);print(g,dict(agg),flush=True)
    dump(C/'cohort.json',plan);dump(C/'receipt.json',receipt);dump(C/'source.json',{g:[{k:v for k,v in r.items() if k in ('id','day','gap','sha','pixel')} for r in z] for g,z in plan.items()})
    print('cohort',sha((C/'cohort.json').read_bytes()),'prediction input',sha((C/'source.json').read_bytes()))
if __name__=='__main__':main()

