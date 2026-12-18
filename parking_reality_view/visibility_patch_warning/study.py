from pathlib import Path
import sys,hashlib,json,os,tarfile
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/visibility-patch-warning';BASE=Path(os.environ['LOCALAPPDATA']);ST=BASE/'ParkingVisibilityPatchWarning01'
sys.path.insert(0,str(ROOT/'vehicle_masks'));from data import META,cv2
from registry import meta_paths,meta_doc
from vpw import *
def sh(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):
 b=(json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(b)
def code():return {n:sh((P/n).read_bytes())for n in ('study.py','vpw.py')}
def small(r):
 b=(META/r['file_name']).read_bytes();h=sh(b);im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_GRAYSCALE);assert list(im.shape)==[r['height'],r['width']];return h,cv2.resize(im,(128,96),interpolation=cv2.INTER_AREA)
def inventory():
 cp=BASE/'ParkingCameraTripletReplication01/inventory.json';assert sh(cp.read_bytes())==rd(ROOT/'reports/camera-triplet-replication/inventory.json')['h'];ex={v['h']for g in rd(cp)['groups']for v in g['items']};sel=[];used=set(ex)
 for cam,fp in enumerate(meta_paths()[:9],1):
    with tarfile.open(fp)as tf:
       f,=[m for m in tf if m.isfile()and m.name.endswith('.json')];raw=tf.extractfile(f).read().decode();rows,_=json.JSONDecoder().raw_decode(raw[raw.index('[',raw.index('"images"')):])
    rows.sort(key=lambda r:(r['date'],r['time'],r['id']))
    def sub(ll,n):
       out=[]
       for r in ll:
          h=sh((META/r['file_name']).read_bytes())
          if h not in used:out.append((h,r))
       assert len(out)>=n;pick=[out[(2*j+1)*len(out)//(2*n)]for j in range(n)]
       for h,r in pick:assert h not in used;used.add(h)
       return [dict(file_name=r['file_name'],width=r['width'],height=r['height'],id=r['id'],hash=h)for h,r in pick]
    sel.append(dict(cam=cam,ref=sub(rows[:len(rows)//3],8),test=sub(rows[-(len(rows)//3):],12)))
 return sel
def freeze():
 cv2.setNumThreads(1);sel=inventory();training={'F':[],'L':[]}
 def get(r):
    h,v=small(r);assert h==r['hash'];return v
 for v in sel[:3]:
    refs=prep([get(r)for r in v['ref']])
    for r in v['test']:
       for a,s in scores(refs,get(r)).items():training[a].extend(s.ravel().tolist())
 thr={a:float(np.quantile(s,.975,method='higher'))for a,s in training.items()};assert all(len(s)==36*192 for s in training.values())
 fixes=[];ix=wr(ST/'inputs.json',sel)
 for v in sel[3:]:
    refs=prep([get(r)for r in v['ref']])
    for r in v['test']:
       ims,tar=interventions(get(r),r['hash']);sub={}
       for k,im in ims.items():
          cl=classify(scores(refs,im),thr);sub[k]={a:np.flatnonzero(m).tolist()for a,m in cl.items()}
       fixes.append(wr(ST/'warnings'/f"{len(fixes)}.json",dict(cam=v['cam'],id=r['id'],warnings=sub,h=r['hash'])))
 h=wr(ST/'seal.json',dict(code=code(),inputs=ix,files=fixes,thr=thr));wr(OUT/'seal.json',dict(code=code(),seal=h,thr=thr,setup=72,calibration=36,evaluation=72,development_cells=36*192));print('warning grids frozen',len(fixes),thr)
def score():
 from scipy.ndimage import label
 cv2.setNumThreads(1);seal=rd(ST/'seal.json');assert seal['code']==code()and sh((ST/'seal.json').read_bytes())==rd(OUT/'seal.json')['seal'] and sh((ST/'inputs.json').read_bytes())==seal['inputs'];sel=rd(ST/'inputs.json');ct={a:{k:Counter(dict(n=0,tp=0,fp=0,fn=0,clear=0,warn_photos=0,inside=0,inside_warn=0,outer=0,outer_warn=0))for k in 'CDABT'}for a in 'FL'};j=0
 from geometry import boxes_xyxy,allowed
 for v,fp in zip(sel[3:],meta_paths()[3:9],strict=True):
    doc=meta_doc(fp);images={r['id']:r for r in doc['images']};annotations=defaultdict(list)
    for z in doc['annotations']:annotations[z['image_id']].append(z)
    refs=prep([small(r)[1]for r in v['ref']])
    for r in v['test']:
       f=ST/'warnings'/f'{j}.json';assert sh(f.read_bytes())==seal['files'][j];wrn=rd(f);j+=1;assert (wrn['cam'],wrn['id'],wrn['h'])==(v['cam'],r['id'],r['hash']);_,im=small(r);inputs,target=interventions(im,r['hash']);assert target.sum()==12;anno=annotations[r['id']];bb=boxes_xyxy(anno);bb=bb[allowed(bb,images[r['id']]['annotationsRectangle'],False)];x=np.clip(((bb[:,0]+bb[:,2])*8/r['width']).astype(int),0,15);y=np.clip(((bb[:,1]+bb[:,3])*6/r['height']).astype(int),0,11)
       for k in 'CDABT':
          span=np.zeros((H,W),bool)if k in 'CD'else target;sep=span[y,x];raw=scores(refs,inputs[k])
          for a in 'FL':
             mask=np.zeros((H,W),bool);mask.ravel()[wrn['warnings'][k][a]]=1;lab,n=label(raw[a]>seal['thr'][a]);sz=np.bincount(lab.ravel());sz[0]=0;assert np.array_equal(mask,sz[lab]>=4)
             good=int((mask&span).sum());false=int((mask&~span).sum());miss=int((~mask&span).sum());loc=mask[y,x];assert (good,false,miss)==(len(set(np.flatnonzero(mask))&set(np.flatnonzero(span))),len(set(np.flatnonzero(mask))-set(np.flatnonzero(span))),len(set(np.flatnonzero(span))-set(np.flatnonzero(mask))))
             ct[a][k].update(n=1,tp=good,fp=false,fn=miss,clear=int((~span).sum()),warn_photos=int(mask.any()),inside=int(sep.sum()),inside_warn=int((loc&sep).sum()),outer=int((~sep).sum()),outer_warn=int((loc&~sep).sum()))
 d=dict(code=code(),counts=ct);q=calc(d);wr(OUT/'measurements.json',d);wr(OUT/'summary.json',q);print(q['criteria'],[(a,k,round(q['methods'][a][k]['f1'] or 0,3))for a in 'FL'for k in 'ABT'])
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

