from vf_io import *
from vf_stats import calc
sys.path.insert(0,str(ROOT/'bay_anchor'))
from anchor_data import data_for
def main():
 rows,gp=cohorts();s=read(STORE/'seal.json');wp=STORE/'decisions.json';assert sha(wp)==s['hash'];allr=read(wp);d=dict(by={},excluded={},checks=0,polygons=0,missing_labels={});dig={}
 with (SRC/'public-private.bin').open('rb') as f:
    for g,(tr,te,nat) in gp.items():
        rec=[(rows[i]['pixel'],i,str(rows[i]['key']),0) for i in te];lab,dig[g]=data_for(g,rec,'cars');z={k:dict(rows=0,yes=0,bad=0,good=0,plain=0) for k in 'SVCHR'};ng=0
        for i in te:
            r=rows[i];
            if str(r['key']) not in lab:
                ng+=16;d['missing_labels'][g]=d['missing_labels'].get(g,0)+1;continue
            im=image(f,r);gg=grid(im.shape);wh=r['size'];ww,hh=wh;mask=np.zeros((hh,ww),np.uint8);zone,annotations=lab[str(r['key'])]
            for a in annotations:
                assert a.get('iscrowd',0)==0 and isinstance(a['segmentation'],list)
                for poly in a['segmentation']:
                    coords=np.rint(np.asarray(poly).reshape(-1,2)).astype(np.int32)
                    if len(coords)>=3:cv2.fillPoly(mask,[coords],1);d['polygons']+=1
            small=cv2.resize(mask,im.shape[::-1],interpolation=cv2.INTER_NEAREST);area=cover(small,gg);plain=[]
            for ci,(x,y) in enumerate(gg):
                assert int(area[ci])==int(small[y-12:y+13,x-12:x+13].sum());d['checks']+=1;plain.append(np.std(im[y-12:y+13,x-12:x+13])<10)
            valid=eligible(gg,zone,wh,im.shape);ms=allr[g][str(i)]
            for j in range(16):
                if not all(valid[ms[k][j]] for k in 'SVCH'):ng+=1;continue
                for k,idx in ms.items():
                    v=z[k];v['rows']+=1;h=idx[j]
                    if h<0:assert k=='R';continue
                    v['yes']+=1;b=area[h]>=63;v['bad']+=int(b);v['plain']+=int(not b and plain[h]);v['good']+=int(not b and not plain[h])
        assert z['H']['rows']+ng==len(te)*16;d['by'][g]=z;d['excluded'][g]=ng
 out=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(out));put(OUT/'method-seal.json',canonical(dict(code=s['code'],public_annotations=dig)));print('evaluated',d['checks'],d['polygons'],d['excluded'],out['criteria'])
if __name__=='__main__':main()

