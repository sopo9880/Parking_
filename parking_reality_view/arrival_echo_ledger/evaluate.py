from sources import *
def main():
    q=C/'records.json';rh=sha(q);assert rh==(C/'seal.txt').read_text();md=models();maps,truth=refs(md);rows=json.loads(q.read_bytes());cover=Counter();scopes=defaultdict(lambda:defaultdict(Counter))
    for g,d,a,b,cams,arms,trace in rows:
        keys=('all','g'+str(g+1),'cams'+str(len(cams)));cover['bundles']+=1
        for k,v in trace.items():cover['source_'+k]+=v
        subset=[(truth.get((c,d,a)),truth.get((c,d,b))) for c in cams]
        if any(lo is None or hi is None for lo,hi in subset):cover['unlabelled_bundle']+=1;continue
        y=defaultdict(set)
        for lo,hi in subset:
            for k in lo:y[k].add((lo[k],hi[k]))
        conflicting=sum(len(v)!=1 for v in y.values());yes={k for k,v in y.items() if v=={(0,1)}}
        cover['labelled']+=1;cover['slot_groups_conflicting']+=conflicting
        for tag in keys:scopes[tag]['coverage']['bundles']+=1;scopes[tag]['coverage']['conflicting_bundles' if conflicting else 'clean_bundles']+=1
        for arm,parts in arms.items():
            ev=Counter();found=set()
            for part in parts:
                ids=[maps[c][0].get(i) for c,i in part]
                if None in ids or any(len(y[k])!=1 for k in ids):kind='unknown'
                elif len(set(ids))>1:kind='different'
                elif ids[0] in yes:kind='confirmed_arrival';found.add(ids[0])
                else:kind='same_nonarrival'
                if len(part)>1:
                    ev['merged']+=1;ev['merge_'+kind]+=1;ev['reduction_'+kind]+=len(part)-1
            ev['supported_unique_arrivals']+=len(found);ev['issued']+=len(parts)
            if not conflicting:
                delta=len(parts)-len(yes);ev['absolute_error']+=abs(delta);ev['exact']+=int(delta==0);ev['official_arrivals_clean']+=len(yes);ev['issued_clean']+=len(parts)
            for tag in keys:scopes[tag][arm].update(ev)
    z=scopes['all'];l=z['L'];o=z['O'];cov=z['coverage'];crit=[l['reduction_confirmed_arrival']>=8,l['merge_different']==0,l['merged']>0 and 5*(l['merged']-l['merge_unknown'])>=4*l['merged'],cov['clean_bundles']>=20 and o['absolute_error']>0 and 10*l['absolute_error']<=9*o['absolute_error'],l['exact']>=o['exact']+3,l['supported_unique_arrivals']>=o['supported_unique_arrivals']]
    res=dict(seal=rh,coverage=cover,by_scope=scopes,criteria=crit);dump(O/'results.json',res);print(cover,crit,z)
if __name__=='__main__':main()
