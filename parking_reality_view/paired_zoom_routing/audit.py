from pz_context import *
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('prior_mfa_audit',R/'map_free_arrival/audit.py');alt=importlib.util.module_from_spec(spec);spec.loader.exec_module(alt)
def other_route(f0,f1):
    es=[]
    for f in [f0,f1]:
        a=cv2.resize(f,(320,180),interpolation=cv2.INTER_AREA).astype(float)
        d=np.array([-1.,0,1]);s=np.array([1.,2.,1.])
        es.append(abs(cv2.sepFilter2D(a,-1,d,s,borderType=cv2.BORDER_REFLECT_101))+abs(cv2.sepFilter2D(a,-1,s,d,borderType=cv2.BORDER_REFLECT_101)))
    dv=es[1]-es[0];z=np.where(dv>=0,dv,.5*dv);vals=[]
    for offy,offx in [(0,0),(0,160),(90,0),(90,160)]:
        means=[float(np.sum(z[y:y+8,x:x+8])/64) for y in range(offy,offy+88,8) for x in range(offx,offx+160,8)]
        vals.append(sum(sorted(means,reverse=True)[:5])/5)
    return vals
def main():
    f=C/'pack.json';pk=json.loads(f.read_bytes());res=json.loads((O/'results.json').read_bytes());assert sha(f.read_bytes())==res['frozen'];n=arms=calls=0
    for co in PIN:
        ss,pr,field=source(co)
        for g,rows in ss.items():
            recs=[(None,0,str(k),1) for r in rows for k in r['id']];sp,_=data_for(g,recs,'spots');ca,_=data_for(g,recs,'cars');ims={k['id']:k for k in all_images(g)};calc={a:Counter() for a in 'HPT'};eq=nt=0
            for row,st,z in zip(rows,pr[g],pk['cohorts'][co][g],strict=True):
                k0,k1=map(str,row['id']);gg=[cv2.cvtColor(read(ims[i])[2],cv2.COLOR_BGR2GRAY) for i in row['id']];score=other_route(*gg);assert np.allclose(score,z['scores'],atol=1e-5) and int(np.argmax(score))==z['T'] and z['P']==FIX[g];eq+=int(z['P']==z['T']);calls+=2*len(set((z['P'],z['T'])));df=gg[1].astype(float)-gg[0]
                zone,ann=ca[k1];reference=[[x,y,x+w,y+h] for a in ann for x,y,w,h in [a['bbox']]];lab,_=alt.tag_ann(sp[k0][1],sp[k1][1],ann);ax=[i for i,b in enumerate(reference) if inzone(b,zone)];pos={i for i in ax if lab.get(i)=='arrival'};nt+=len(pos);tps={}
                for mode in 'HPT':
                    old=[v[field] for v in st]
                    if mode!='H':
                        k=z[mode];ext=z['extra'][str(k)];cx0=(k%2)*640;cy0=(k//2)*360
                        for ex in ext:
                            for l,t,r,b in ex:assert cx0<=(l+r)/2<cx0+640 and cy0<=(t+b)/2<cy0+360
                        old=[a+b for a,b in zip(old,ext)]
                    linked=set(alt.links(*old).values());prop={i for i,b in enumerate(old[1]) if i not in linked and alt.vision(df,b)};assert prop==set(z['arms'][mode]);q=calc[mode]
                    dx=[i for i,b in enumerate(old[1]) if inzone(b,zone)];hit={dx[i]:ax[j] for i,j in alt.links([old[1][i] for i in dx],[reference[j] for j in ax]).items()};q['arrival_detected']+=len(pos&set(hit.values()));q['outside']+=len(prop-set(dx));prop&=set(dx);q['issued']+=len(prop)
                    for j in prop:q[lab.get(hit[j],'other_car') if j in hit else 'no_car_link']+=1
                    tps[mode]=set(hit[j] for j in prop if j in hit)&pos;arms+=1
                for a in 'PT':
                    q=calc[a];q['retained_vs_H']+=len(tps['H']&tps[a]);q['new_vs_H']+=len(tps[a]-tps['H']);q['lost_vs_H']+=len(tps['H']-tps[a])
                n+=1
            t=res['cohorts'][co][g];assert all(dict(c)==t['arms'][key] for key,c in calc.items()) and eq==t['routes_agree'] and nt==t['arrival_truth']
    assert calls==res['crop_calls']==pk['calls'];out=dict(mismatches=0,pairs=n,method_pairs=arms,crop_calls=calls);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

