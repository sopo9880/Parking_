from br_context import *
from revisit import keep
def main():
    pp=prior();clip=json.loads((C/'crops.json').read_bytes());allz={}
    for co in PIN:
        src,pr,field=source(co);allz[co]={}
        for g,rows in src.items():
            keys=[(None,0,str(k),1) for r in rows for k in r['id']];sp,_=data_for(g,keys,'spots');ca,_=data_for(g,keys,'cars');arms={s:Counter() for s in ('O','F','R','D')};sel=Counter()
            for row,st,z,pkt in zip(rows,pr[g],pp[co][g],clip['sites'][co][g],strict=True):
                a,bb=map(str,row['id']);zone,ann=ca[bb];db=allbox(st,z,field);ab=gtboxes(ann);lab,_=vehicle_truth(sp[a],sp[bb],ann);dx=[j for j,b in enumerate(db) if inzone(b,zone)];ax=[j for j,b in enumerate(ab) if inzone(b,zone)]
                links={dx[i]:ax[j] for i,j in match(db[dx],ab[ax]).items()};ids=z['arms']['T'];sel['total_candidates']+=len(ids);sel['selected']+=len(pkt)
                for j in ids:
                    keepmask={'O':True,'F':True,'R':True,'D':True}
                    if str(j) in pkt:
                        before,after=[k['positive'] for k in pkt[str(j)]['ends']];keepmask.update(keep(before,after));sel['before_positive']+=int(before);sel['after_positive']+=int(after);sel['both_positive']+=int(before and after)
                    category='outside' if j not in dx else 'no_car_link' if j not in links else lab.get(links[j],'other_car')
                    for s,c in arms.items():
                        if keepmask[s]:c[category]+=1;c['issued']+=int(category!='outside')
            O0,F,Rv,D=[arms[k] for k in ('O','F','R','D')];div=lambda n,d:n/d if d else 0
            cs=[O0['stable']>0 and Rv['stable']<=.75*O0['stable'],O0['arrival']>0 and Rv['arrival']>=.95*O0['arrival'],Rv['stable']+5<=F['stable'],div(Rv['arrival'],Rv['issued'])>=.05+div(O0['arrival'],O0['issued']),D['arrival']==Rv['arrival'],D['stable']+2<=Rv['stable']]
            allz[co][g]=dict(pairs=len(rows),opportunities=sel,arms=arms,criteria=cs)
    result=dict(cohorts=allz,criteria=[all(v) for v in zip(*(z['criteria'] for z in allz['natural'].values()))],crop_calls=clip['calls'],sealed=sha((C/'crops.json').read_bytes()));dump(O/'results.json',result);print(result)
if __name__=='__main__':main()

