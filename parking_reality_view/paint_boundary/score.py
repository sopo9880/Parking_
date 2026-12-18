"""The manually specified spots are read here after the blind image coordinate maps are frozen."""
from paintdata import *
from surface import measure
from paintstats import summary
from data import META
import cv2,tarfile
from collections import defaultdict,Counter
def refs(g,rows,idx):
    cnr=g.startswith('cam')
    sub='CNRPark-EXT/cnr-camera-'+g[3:]+'_spots' if cnr else 'PKLot/ufpr05_spots'
    ar=META/('annotations/original/spots/'+sub+'.tar.xz');bhash=hashlib.file_digest(ar.open('rb'),'sha256').hexdigest()
    with tarfile.open(ar) as t:
        m,=[m for m in t if m.isfile() and m.name.endswith('.json')];doc=json.load(t.extractfile(m))
    lookup={rows[i]['key']:i for i in idx};need={};result={}
    for im in doc['images']:
        if cnr:
            day,hh,mm,ss=Path(im['file_name']).stem.split('_');assert int(ss)==0;k=g[3:]+'/'+day+'/'+str(int(hh)*60+int(mm))
        else:k=str(im['id'])
        if k not in lookup:continue
        i=lookup[k];assert rows[i]['size']==[im['width'],im['height']] and im['id'] not in need
        need[im['id']]=i;result[i]=[im,[]]
    for a in doc['annotations']:
        if a['image_id'] in need:result[need[a['image_id']]][1].append(a)
    return result,bhash
def target(im,anns):
    w,h=im['width'],im['height'];ny=round(800*h/w)
    v=np.zeros((ny,800),np.uint8);s=np.array([800/w,ny/h])
    for ann in anns:
        for q in ann['segmentation']:
            pts=np.array(q,float).reshape(-1,2);assert len(pts)>=3
            xy=np.rint(pts*s).astype(np.int32);cv2.polylines(v,[xy],True,1,1,lineType=cv2.LINE_8)
    roi=np.ones_like(v,bool);rr=im.get('annotationsRectangle')
    if rr is not None:
        x,y,dx,dy=rr;x0,y0=np.ceil(np.array([x,y])*s-.5).astype(int);x1,y1=np.ceil(np.array([x+dx,y+dy])*s-.5).astype(int)
        roi[:]=False;roi[max(0,y0):min(ny,y1),max(0,x0):min(800,x1)]=1
    return v,roi
def run():
    rows=inventory();pr=partitions(rows);frozen=json.loads((STORE/'seal.json').read_bytes());assert seal(pr)==frozen['maps']
    cells={};meta={};checks=0
    for g,(obs,hold) in pr.items():
        assert not set(obs)&set(hold);rs,md=refs(g,rows,hold);meta[g]=md
        pred=dec(out(g).read_bytes());assert len(pred)==3
        counts={k:np.zeros(4,np.int64) for k in 'SMVD'};miss=0;n=0;poly=0;gg=set()
        for j in hold:
            if j not in rs or not rs[j][1]:miss+=1;continue
            image,anns=rs[j];v,roi=target(image,anns);gg.add(sha(v.tobytes()+roi.tobytes()));n+=1;poly+=len(anns)
            assert v.shape==pred[0].shape
            for k,a in zip('SMVD',[*pred,np.flip(pred[2],axis=(0,1))],strict=True):
                counts[k]+=measure(a,v,roi);checks+=2
        assert n>0
        cells[g]=dict(frames=n,missing=miss,polygon_observations=poly,distinct_reference_maps=len(gg),methods={k:v.tolist() for k,v in counts.items()})
    data={'cameras':cells,'two_distance_checks':checks};tim=json.loads((STORE/'timing.json').read_bytes())
    put(OUT/'counts.json',canonical(data));put(OUT/'seal.json',canonical(dict(**frozen,public_label_archives=meta)))
    put(OUT/'timing.json',canonical({'n':len(tim),'min_ms':round(min(tim.values()),2),'median_ms':round(float(np.median(list(tim.values()))),2),'max_ms':round(max(tim.values()),2)}))
    s=summary(data);put(OUT/'summary.json',canonical(s));print(json.dumps(s),flush=True);print('meta',[(g,r['frames'],r['missing'],r['distinct_reference_maps'],r['polygon_observations']) for g,r in cells.items()],checks)
if __name__=='__main__':run()

