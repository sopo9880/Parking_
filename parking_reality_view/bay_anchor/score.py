from anchor_data import *
from surface_inclusion import matrix
from astats import summary
def run():
    gs=groups();old=json.loads((STORE/'seal.json').read_bytes());assert seal(gs)==old['predictions']
    groupsout={};mh={};pc=0;near=0
    for name,rs in sorted(gs.items()):
        if name=='ufpr05':continue
        car,cd=data_for(name,rs,'cars');sp,sd=data_for(name,rs,'spots');mh[name]=[cd,sd];tot=Counter();cs={k:Counter(uc=0,any=0,multi=0,none=0,wrong=0) for k in 'CFKM'};dist=defaultdict(list)
        for k,row in enumerate(rs):
            key=row[2];pix=row[0]
            if key not in car or key not in sp:tot['missing_frame']+=1;continue
            b,f=cached(row);ok,polys,ct=reference(car[key],sp[key],b);tot.update(ct)
            pk=json.loads(packet(name,k).read_bytes());assert pk['pixel']==pix and all(len(pk['xy'][v])==len(b) for v in 'CFKM')
            for arm in 'CFKM':
                points=[pk['xy'][arm][i] for i,j,c,a in ok];mm,n,hs=matrix(points,polys);pc+=n;near+=hs
                for res,xy,(j,si,target,area) in zip(mm,points,ok,strict=True):
                    hits=int(res.sum());yes=bool(res[si]);z=cs[arm];z['any']+=int(yes)
                    z['uc' if yes and hits==1 else 'multi' if hits>=2 else 'wrong' if hits==1 else 'none']+=1
                    dist[arm].append(float(np.linalg.norm(np.array(xy)-target)/np.sqrt(area)))
        for arm,a in cs.items():
            x=sorted(dist[arm]);l=len(x);assert l==tot['matched'] and l>0
            a['median_bounds']=[x[(l-1)//2],x[l//2]];assert abs(sum(a['median_bounds'])/2-float(np.median(x)))<1e-12
        groupsout[name]=dict(counts=tot,methods=cs);print('checked',name,dict(tot),flush=True)
    d=dict(cameras=groupsout,independent_inclusion_checks=pc,boundary_ties=near);put(OUT/'counts.json',canonical(d));put(OUT/'seal.json',canonical(dict(**old,test_labels=mh)))
    s=summary(d);put(OUT/'summary.json',canonical(s));print('RESULT',json.dumps(dict(macro=s['macro'],gates=s['gates'],transfer={n:s['cameras'][n] for n in ('pucpr','ufpr04')},independent=pc,ties=near)),flush=True)
if __name__=='__main__':run()

