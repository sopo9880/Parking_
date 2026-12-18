"""Independent set, time, component and quantitative reconciliation."""
from sources import *
def audit():
    src=source();raw=defaultdict(dict)
    for c,d,a,b,q in src:raw[(c-1)//3,d,a,b][c]=({j for j,f in enumerate(q[0]) if f=='1'},{j for j,f in enumerate(q[2]) if f=='1'})
    model=models();gs=[graph(model,tri) for tri in TRIOS];maps,truth=refs(model);f=C/'records.json';rows=json.loads(f.read_bytes());res=json.loads((O/'results.json').read_bytes());assert sha(f)==res['seal'];assert len(rows)==sum(len(c)>1 for c in raw.values())
    actual=Counter();s=defaultdict(lambda:defaultdict(Counter));pc=nodes=0
    for g,d,a,b,cam,arms,trace in rows:
        cc=raw.pop((g,d,a,b));assert set(cc)==set(cam);base={(c,i) for c,(n,e) in cc.items() for i in n};allp={(c,i) for c,(n,e) in cc.items() for i in e};adj=defaultdict(set)
        for x,y in gs[g]:
            if x in allp and y in allp:adj[x].add(y);adj[y].add(x)
        p0,single=set(),defaultdict(set);tr=Counter()
        for x in allp-base:
            withbase=adj[x]&base;tr[['zero','one','many'][min(2,len(withbase))]]+=1
            if len(withbase)==1:single[next(iter(withbase))].add(x)
        for k,kids in single.items():
            if len(set(v[0] for v in kids))<len(kids):tr['ambiguous_fanout']+=len(kids)
            else:p0.add(frozenset({k}|kids))
        def remaining(parts):return allp-set().union(*parts)
        L=p0|{frozenset([v]) for v in remaining(p0)};gr=[]
        for x in sorted(allp):
            hit=next((q for q in gr if all(h[0]!=x[0] and x in adj[h] for h in q)),None)
            if hit is None:gr.append({x})
            else:hit.add(x)
        want=dict(B={frozenset([v]) for v in base},O={frozenset([v]) for v in allp},L=L,G={frozenset(q) for q in gr})
        for arm,rr in arms.items():assert want[arm]=={frozenset(tuple(x) for x in pp) for pp in rr};pc+=len(rr);nodes+=sum(map(len,rr))
        assert tr==Counter(trace);actual['bundles']+=1
        for k,v in trace.items():actual['source_'+k]+=v
        if any((c,d,t) not in truth for c in cam for t in (a,b)):actual['unlabelled_bundle']+=1;continue
        codes=defaultdict(set)
        for c in cam:
            u,v=truth[c,d,a],truth[c,d,b]
            for k in u:codes[k].add(2*u[k]+v[k])
        conflicts={k for k,bits in codes.items() if len(bits)!=1};arrival={k for k,bits in codes.items() if bits=={1}}
        actual['labelled']+=1;actual['slot_groups_conflicting']+=len(conflicts)
        scopes=['all','g'+str(g+1),'cams'+str(len(cam))]
        for sc in scopes:
            s[sc]['coverage']['bundles']+=1;s[sc]['coverage']['conflicting_bundles' if conflicts else 'clean_bundles']+=1
        for arm,parts in want.items():
            supported=set();z=Counter(issued=len(parts))
            for part in parts:
                ids={maps[c][0].get(j,-99) for c,j in part};h='unknown' if -99 in ids or ids&conflicts else 'different' if len(ids)>1 else 'same_nonarrival' if ids.isdisjoint(arrival) else 'confirmed_arrival'
                if h=='confirmed_arrival':supported.update(ids)
                if len(part)>1:z['merged']+=1;z['merge_'+h]+=1;z['reduction_'+h]+=len(part)-1
            z['supported_unique_arrivals']+=len(supported)
            if not conflicts:z['absolute_error']+=abs(len(parts)-len(arrival));z['exact']+=len(parts)==len(arrival);z['official_arrivals_clean']+=len(arrival);z['issued_clean']+=len(parts)
            for sc in scopes:s[sc][arm].update(z)
    assert all(len(c)==1 for c in raw.values()) and actual==Counter(res['coverage'])
    for sc,v in res['by_scope'].items():
        for ar,cc in v.items():assert s[sc][ar]==Counter(cc)
    ov=s['all']['O'];l=s['all']['L'];assert res['criteria']==[l['reduction_confirmed_arrival']>=8,not l['merge_different'],l['merged']>0 and (l['merged']-l['merge_unknown'])/l['merged']>=.8,s['all']['coverage']['clean_bundles']>=20 and ov['absolute_error']>0 and l['absolute_error']/ov['absolute_error']<=.9,l['exact']-ov['exact']>=3,l['supported_unique_arrivals']>=ov['supported_unique_arrivals']]
    verify=dict(mismatches=0,bundles=len(rows),cluster_instances=pc,member_instances=nodes,gates=6);dump(O/'audit.json',verify);print(verify)
if __name__=='__main__':audit()
