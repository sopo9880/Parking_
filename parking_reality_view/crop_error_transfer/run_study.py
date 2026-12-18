from pathlib import Path
import sys,os,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports'/'crop-error-transfer';S=Path(os.environ.get('CET01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingCropErrorTransfer01'))
sys.path.insert(0,str(ROOT/'local_evidence_intervention'));import observe as old
from observe import sha,put,read,picture_list,SETS,prev
from visual import desc,train,predict,np
from cet_stats import rank_evidence,calc
from bridge import arch
from registry import meta_doc
from geometry import boxes_xyxy,allowed,bb,match
from collections import defaultdict
HASH='5548d7c24cbe9741c22cbd61058b0d501a0595029382dc82fdf04c342dac7992'
def feature_inputs():
 z=(old.S/'seal.json').read_bytes();assert sha(z)==HASH;s=json.loads(z);groups={}
 for ds in SETS:
    rows=[];rr=picture_list(ds);inds=prev.ids(len(rr))
    for jj,h in sorted(s['packets'][ds].items(),key=lambda t:int(t[0])):
       j=int(jj);b=(old.S/ds/f'{j}.json').read_bytes();assert sha(b)==h;v=json.loads(b);r=rr[inds[j]];_,px,im=read(r);assert px==v['px'] and r['id']==v['key'];rows.append(dict(k=v['key'],b=v['O'],f=[desc(im,p)for p in v['O']],conf=v['conf']))
    groups[ds]=rows
 return groups
def labels(ds,rows):
 doc=meta_doc(arch(ds));images={r['id']:r for r in doc['images']};ann=defaultdict(list)
 for a in doc['annotations']:ann[a['image_id']].append(a)
 y=[];valid=[]
 for row in rows:
    k=row['k'];zone=images[k]['annotationsRectangle'];g=boxes_xyxy(ann[k]);g=g[allowed(g,zone,False)];b=np.array(row['b']).reshape(-1,4);ok=np.where(allowed(b,zone,False))[0];m=match(bb(b[ok],g),.5);truth={int(ok[i])for i in m};eligible=set(ok.tolist());y+=[int(i not in truth) for i in range(len(b))];valid.extend(i in eligible for i in range(len(b)))
 return np.array(y),np.array(valid)
def arrays(rows):
 f=np.asarray([v for r in rows for v in r['f']]);c=np.asarray([v for r in rows for v in r['conf']]);return dict(A=f,C=np.column_stack((f,c))),c
def freeze():
 g=feature_inputs();code={n:sha((P/n).read_bytes())for n in ('visual.py','cet_stats.py','run_study.py')};files={};diagnostic={}
 for dest in sorted(g):
    source,=set(g)-{dest};xsource,csource=arrays(g[source]);xdest,cdest=arrays(g[dest]);y,valid=labels(source,g[source]);a={'F':(1-cdest).tolist()};sig={}
    for name in 'AC':
       model=train(xsource[name][valid],y[valid]);score=predict(model,xdest[name]);a[name]=score
       sig[name]=dict(hash=hashlib.sha256(b''.join(np.asarray(v,dtype='<f8').tobytes()for v in model[:3])).hexdigest(),maxgradient=model[3])
    z=dict(dest=dest,train=source,score=a,code=code);put(S/(dest+'.json'),z);files[dest]=sha((S/(dest+'.json')).read_bytes());diagnostic[dest]=dict(source=source,n=int(valid.sum()),errors=int(y[valid].sum()),model=sig)
 seal=dict(files=files,train=diagnostic,code=code,input=HASH);put(S/'seal.json',seal);put(O/'seal.json',seal);print('sealed two held-out runs',files,flush=True)
def score():
 s=json.loads((S/'seal.json').read_bytes());assert all(sha((P/n).read_bytes())==h for n,h in s['code'].items());g=feature_inputs();d={}
 for ds,rows in g.items():
    b=(S/(ds+'.json')).read_bytes();assert sha(b)==s['files'][ds];z=json.loads(b);assert z['dest']==ds and z['train']!=ds;y,valid=labels(ds,rows);keys=np.where(valid)[0];d[ds]={a:rank_evidence([v[int(i)]for i in keys],y[valid].tolist())for a,v in z['score'].items()}
 q=calc(d);put(O/'measurements.json',d);put(O/'summary.json',q);print(q,{k:{a:(v['n'],v['errors'],v['hits'],v['ap'])for a,v in r.items()}for k,r in d.items()},flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
