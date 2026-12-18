from br_context import *
import hashlib,math,importlib.util
spec=importlib.util.spec_from_file_location('mfa_independent',R/'map_free_arrival/audit.py');alt=importlib.util.module_from_spec(spec);spec.loader.exec_module(alt)
def bound(x,y,N,minimum):
    w=max(minimum,math.ceil(4*(y-x)));w=min(w,N);a=round((x+y)/2-w/2);a=min(max(0,a),N-w);return a,a+w
def calc(a,boxes):
    a=np.asarray(a,float);b=np.asarray(boxes,float).reshape(-1,4)
    if not len(b):return 0.
    I=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(1);U=np.prod(a[2:]-a[:2])+(b[:,2:]-b[:,:2]).prod(1)-I;return float(np.max(I/np.maximum(1.e-12,U)))
def main():
    pp=prior();c=json.loads((C/'crops.json').read_bytes());res=json.loads((O/'results.json').read_bytes());assert res['sealed']==sha((C/'crops.json').read_bytes());actual=pair_count=checked=0
    for co in PIN:
        ss,pr,field=source(co)
        for g,rows in ss.items():
            keys=[(None,0,str(k),1) for r in rows for k in r['id']];sp,_=data_for(g,keys,'spots');ca,_=data_for(g,keys,'cars');sums={k:Counter() for k in 'OFRD'};counts=Counter()
            for r,st,z,re in zip(rows,pr[g],pp[co][g],c['sites'][co][g],strict=True):
                pair_count+=1;ids=z['arms']['T'];candidate=sorted(ids,key=lambda j:hashlib.sha256('|'.join(map(str,['BRV01',co,g,r['id'][1],j])).encode()).hexdigest())[:2]
                assert set(map(int,re))==set(candidate);db=list(st[1][field])+z['extra'][str(z['T'])][1];bb=ca[str(r['id'][1])];zone,anns=bb;gt,_=alt.tag_ann(sp[str(r['id'][0])][1],sp[str(r['id'][1])][1],anns);refs=[[x,y,x+w,y+h] for a in anns for x,y,w,h in [a['bbox']]]
                dx=[i for i,b in enumerate(db) if inzone(b,zone)];ax=[i for i,b in enumerate(refs) if inzone(b,zone)];mat={dx[i]:ax[j] for i,j in alt.links([db[i] for i in dx],[refs[i] for i in ax]).items()};counts['total_candidates']+=len(ids);counts['selected']+=len(re)
                for j in ids:
                    checked+=1;belongs={'O','F','R','D'}
                    if j in candidate:
                        box=db[j];l,rgt=bound(box[0],box[2],1280,128);t,bot=bound(box[1],box[3],720,96);d=re[str(j)];assert [l,t,rgt,bot]==d['window']
                        flags=[]
                        for e in d['ends']:
                            mv=calc(box,e['boxes']);assert abs(e['best']-mv)<1e-10 and e['positive']==(mv>=.5);flags.append(mv>=.5);actual+=1
                        b,n=flags;counts['before_positive']+=b;counts['after_positive']+=n;counts['both_positive']+=b and n
                        if not n:belongs-={'F','D'}
                        if b:belongs-={'R','D'}
                    ty='outside' if j not in dx else 'no_car_link' if j not in mat else gt.get(mat[j],'other_car')
                    for k in belongs:sums[k][ty]+=1;sums[k]['issued']+=ty!='outside'
            want=res['cohorts'][co][g];assert all(dict(x)==want['arms'][k] for k,x in sums.items()) and dict(counts)==want['opportunities']
    assert actual==res['crop_calls']==c['calls'];out=dict(mismatches=0,pairs=pair_count,candidate_checks=checked,crop_checks=actual);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

