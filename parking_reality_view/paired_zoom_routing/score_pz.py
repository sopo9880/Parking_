from pz_context import *
def main():
    pack=json.loads((C/'pack.json').read_bytes());out={};base_report=json.loads((R/'reports/map-free-arrival/results.json').read_bytes())
    for co in PIN:
        ss,pr,key=source(co);out[co]={}
        for g,rows in ss.items():
            keys=[(None,0,str(k),1) for r in rows for k in r['id']];sp,_=data_for(g,keys,'spots');car,_=data_for(g,keys,'cars');outc={a:Counter() for a in 'HPT'};truth=agreements=0
            for r,st,pk in zip(rows,pr[g],pack['cohorts'][co][g],strict=True):
                k0,k1=map(str,r['id']);zone,ann=car[k1];labels,_=vehicle_truth(sp[k0],sp[k1],ann);abox=gtboxes(ann);aa=[i for i,b in enumerate(abox) if inzone(b,zone)];eligible={i for i in aa if labels.get(i)=='arrival'};truth+=len(eligible);ids={};agreements+=pk['P']==pk['T'];old=boxes(st[1][key])
                for arm in 'HPT':
                    after=old if arm=='H' else np.vstack([old,boxes(pk['extra'][str(pk[arm])][1])]);ix=[j for j,b in enumerate(after) if inzone(b,zone)];links={ix[a]:aa[b] for a,b in match(after[ix],abox[aa]).items()};q=outc[arm];q['arrival_detected']+=len(set(links.values())&eligible);prop=set(pk['arms'][arm]);q['outside']+=len(prop-set(ix));prop&=set(ix);q['issued']+=len(prop)
                    for j in prop:q['no_car_link' if j not in links else labels.get(links[j],'other_car')]+=1
                    ids[arm]=set(links[j] for j in prop if j in links)&eligible
                for arm in 'PT':
                    q=outc[arm];q['new_vs_H']+=len(ids[arm]-ids['H']);q['lost_vs_H']+=len(ids['H']-ids[arm]);q['retained_vs_H']+=len(ids['H']&ids[arm])
            H,Q,T=[outc[k] for k in 'HPT'];base=base_report['cohorts'][co][g];assert truth==base['truth']['arrival'] and all(H[k]==base['arms']['L'].get(k,0) for k in ['arrival','stable','issued','other_car','no_car_link'])
            crit=[T['arrival_detected']>=H['arrival_detected']+5,T['arrival']>=H['arrival']+5,T['arrival']>=Q['arrival']+3,T['stable']<=1.1*H['stable'],H['arrival']>0 and T['retained_vs_H']>=.95*H['arrival'],T['issued']>0 and Q['issued']>0 and T['arrival']*Q['issued']>=Q['arrival']*T['issued']]
            out[co][g]=dict(pairs=len(rows),arrival_truth=truth,routes_agree=agreements,arms=outc,criteria=crit)
    result=dict(cohorts=out,crop_calls=pack['calls'],criteria=[all(x) for x in zip(*(r['criteria'] for r in out['natural'].values()))],frozen=sha((C/'pack.json').read_bytes()));dump(O/'results.json',result);print({co:{g:[(a,dict(v)) for a,v in q['arms'].items()] for g,q in z.items()} for co,z in out.items()},result['criteria'])
if __name__=='__main__':main()

