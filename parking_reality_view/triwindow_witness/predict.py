"""Local GPU only, no annotations/counts read here. Run before score.py."""
import sys,os,hashlib,json
from collections import defaultdict
from storage import *
import numpy as np
from kernel import boxes,zoom_merge,fuse
sys.path.insert(0,str(ROOT/'parking_detector'))
from settings_local import cv,pixel_id,pixels
from direct import RFDirect
import torch

def baseline(mode):
    area=STORE/'predictions'; name='public' if mode=='epfl' else 'site'
    fname='B_NMS-'+name+'-private.jsonl'
    seal=read(area/('B_NMS-'+name+'-seal.json'))
    with check(area/fname,seal['predictions']).open() as f:
        return {r['key']:r['det'] for line in f if (r:=json.loads(line))['source']==mode}
def images(name,selected):
    seal=read(check(STORE/(name+'-seal.json'),{'site':'9692f5a0b6c2f596495a2d21f9984cadbd8ccc0fbf1d074d632386426cbb6e44','public':'b263fec456b17f1450b4a214d0e9a0f564229e9ea434685f7b66d56405c6c83b'}[name]))
    rows=read(check(STORE/(name+'-private.json'),seal['manifest']))
    with check(STORE/(name+'-private.bin'),seal['inputs']).open('rb') as f:
        for r in rows:
            if r['key'] not in selected or (name=='public' and r['source']!='epfl'):continue
            f.seek(r['offset']);raw=f.read(r['length'])
            if name=='site':
                ims=np.frombuffer(raw,np.uint8).reshape(3,486,864,3)
                assert [pixel_id(x) for x in ims]==r['pixel']
            else:
                assert hashlib.sha256(raw).hexdigest()==r['sha']
                ims=[pixels(raw)]; assert pixel_id(ims[0])==r['pixel']
            yield r['key'],ims
def extra(cm):
    sys.path.insert(0,str(ROOT/'view_witness'))
    import site_run as sr
    sr.LAB=WORK
    stamps=sr.check_source(video=True)
    mats=sr.exact.projection(sr.read(sr.base.GRID)['monitor_grid']['grid_xy'],1920,1080)
    want=sorted(int(r['key']) for r in cm if r['grid'] in (1413,1414,1422))
    assert len(want)==3
    for k,im in sr.decode(want,stamps):
        yield str(k),[cv.warpPerspective(im,h,sr.exact.SIZE) for h in mats]
def run():
    WORK.mkdir(exist_ok=True,parents=True)
    if (WORK/'sealed.json').exists():checked_pred();print('Existing seal verified');return
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    pred={}; extra_rows=[]
    cmarea=HOME/'ParkingConsensusMemory20261217'
    check(cmarea/'cm_site.seal.json','96c56998ecdd6f0b8053ac03dc13f40151764c439fc1a53d46c2cde66f1e4c6c')
    cm=locked(cmarea,'cm_site.json','cm_site.seal.json')
    anchors=[r for r in cm if r['grid'] is not None and r['panels'][0]['H']]
    last=max(anchors,key=lambda r:r['grid']); assert last['grid']==1422 and len(last['panels'][0]['H'])==1
    anchor=last['panels'][0]['H'][0]
    with torch.inference_mode():
        model=RFDirect('C960')
        def views(im,public):
            h,w=im.shape[:2];cw=2*w//3
            f=model([im],public)[0]
            l,r=model([np.ascontiguousarray(im[:,:cw]),np.ascontiguousarray(im[:,w-cw:])],public)
            z=zoom_merge(l,r,w);return f,z
        for mode in ('site','epfl'):
            b=baseline(mode)
            tdir=HOME/'ParkingPersistenceAudit20261217'/'temporal'
            rows=locked(tdir,mode+'.json',mode+'.seal.json')
            mapping={(r['key'],r['index'] if mode=='site' else 0):r for r in rows if r['main']}
            sel=set(k for k,j in mapping)
            if mode=='epfl':
                groups=defaultdict(list)
                for k in sel:g,n=k.split('/');groups[g].append((int(n),k))
                sel={k for g in groups.values() for n,k in sorted(g)[::6]}
            assert len(sel)==(124 if mode=='site' else 126)
            pred[mode]=[];prev={}
            for k,ims in images('site' if mode=='site' else 'public',sel):
                for i,im in enumerate(ims):
                    pa=mapping[k,i];d=boxes(pa['arms']['D']);f,z=views(im,mode=='epfl')
                    w,l,links=fuse(d,f,z)
                    row=dict(key=k,idx=i,grid=pa['grid'],B=b[k][i],D=d.tolist(),F=f.tolist(),Z=z.tolist(),W=w.tolist(),L=l.tolist(),links=links)
                    if mode=='site':
                        small=cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(48,27),interpolation=cv.INTER_AREA).astype(float)
                        if i in prev:
                            delta=small-prev[i];row['brightness']=float(abs(delta.mean()));row['appearance']=float(np.abs(delta).mean())
                        prev[i]=small
                    pred[mode].append(row)
                if len(pred[mode])%60==0:print(mode,len(pred[mode]),flush=True)
        for k,ims in extra(cm):
            cmrow=next(r for r in cm if r['key']==k); v=cmrow['panels'][0]
            ref=(v['U'] if v['D'] is None else v['D'])+v['H']
            f,z=views(ims[0],False); _,_,links=fuse(ref,f,z)
            extra_rows.append(dict(grid=cmrow['grid'],F=f.tolist(),Z=z.tolist(),links=links,CM=ref))
    assert len(pred['site'])==372 and len(pred['epfl'])==126 and len(extra_rows)==3
    path=WORK/'predictions.json'
    write(path,dict(**pred,anchor=anchor,breakpoints=extra_rows))
    write(WORK/'sealed.json',dict(sha256=sha(path),rule=sha(HERE/'kernel.py'),predict=sha(HERE/'predict.py'),
                                  weights=model.spec['weight_sha'],counts=[372,126,3]))
    print('Predictions locked:',sha(path))
if __name__=='__main__':run()

