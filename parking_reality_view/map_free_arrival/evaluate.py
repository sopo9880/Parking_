from resources import *
from math_change import match,boxes
def spot_dict(info):
    allp=defaultdict(list)
    for r in info[1]:
        q=canonical(r['segmentation'][0])
        if q:allp[q].append(r)
    return {p:rs[0] for p,rs in allp.items() if len(rs)==1}
def vehicle_truth(s0,s1,cars):
    d0,d1=spot_dict(s0),spot_dict(s1);by=defaultdict(list);sids=Counter()
    for i,c in enumerate(cars):by[c.get('car_id')].append(i)
    for c in s1[1]:
        if c['category_id']==1:sids[c.get('car_id')]+=1
    t={};q=Counter()
    for k,row in d1.items():
        if row['category_id']!=1 or k not in d0:continue
        tag='arrival' if d0[k]['category_id']==0 else 'stable';q[tag+'_spots']+=1
        v=row.get('car_id')
        if not isinstance(v,int) or v<0 or len(by[v])!=1 or sids[v]!=1:q[tag+'_nolink']+=1;continue
        i=by[v][0];assert i not in t;t[i]=tag
    return t,q
def gtboxes(cars):
    return boxes([[x,y,x+w,y+h] for v in cars for x,y,w,h in [v['bbox']]])
def main():
    out={};props=json.loads((C/'proposals.json').read_bytes())
    for co in PIN:
        src,pred,field=source(co);out[co]={}
        for g,rows in src.items():
            records=[(None,0,str(k),1) for row in rows for k in row['id']];sp,_=data_for(g,records,'spots');cars,ch=data_for(g,records,'cars');gt=Counter();arms={v:Counter() for v in 'BGL'}
            for r,z,sel in zip(rows,pred[g],props[co][g],strict=True):
                u,v=map(str,r['id']);zone,ann=cars[v];lab,t=vehicle_truth(sp[u],sp[v],ann);gt.update(t);db=boxes(z[1][field]);ab=gtboxes(ann)
                dx=[i for i,b in enumerate(db) if inzone(b,zone)];ax=[i for i,b in enumerate(ab) if inzone(b,zone)];linked={dx[i]:ax[j] for i,j in match(db[dx],ab[ax]).items()}
                for j,k in lab.items():
                    if j not in ax:gt[k+'_outside']+=1;continue
                    gt[k]+=1;gt[k+'_detected']+=j in linked.values()
                for arm in arms:
                    q=arms[arm]
                    for j in sel[arm]:
                        if j not in dx:q['outside']+=1;continue
                        q['issued']+=1
                        if j not in linked:k='no_car_link'
                        else:k=lab.get(linked[j],'other_car')
                        q[k]+=1
            B,G,L=[arms[k] for k in 'BGL'];T=gt['arrival'];c=[T>=20,T>0 and gt['arrival_detected']>=.65*T,G['arrival']>=B['arrival']+10,G['arrival']>0 and L['arrival']>=.90*G['arrival'],G['stable']>0 and L['stable']<=.75*G['stable'],L['issued']>0 and L['arrival']>=.50*L['issued']]
            out[co][g]=dict(pairs=len(rows),truth=gt,arms=arms,criteria=c,cars_sha=ch)
    result=dict(cohorts=out,criteria=[all(v) for v in zip(*(s['criteria'] for s in out['natural'].values()))],frozen=sha((C/'proposals.json').read_bytes()));dump(O/'results.json',result);print({c:{g:(z['truth'],z['arms']) for g,z in ss.items()} for c,ss in out.items()},result['criteria'])
if __name__=='__main__':main()
