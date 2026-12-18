"""Independent reference loader: missing visible-frame files are unknown/excluded, never zero by default."""
import json,hashlib,zipfile,sys,os
from collections import Counter
from io import BytesIO
from pathlib import Path
import numpy as np
from policy import grid
from hstats import summarize,OUT
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'frame_freshness'))
from records import read,put,sha,ARCHIVE
STORE=Path(os.environ.get('SGH01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingStaleGridHold20261218'))
GT=Path(os.environ.get('SGH01_GT',ARCHIVE.parent/'multiclass_ground_truth.zip'));GH='3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d'
def pack_table():return {stage:{m:Counter() for m in 'KZUDF'} for stage in ('interrupted','normal','recovery')}
def main():
    seal=read(STORE/'seal.json');assert seal['code']=={n:sha((HERE/n).read_bytes()) for n in seal['code']}
    with GT.open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==GH
    hs=hashlib.sha256();cc={};checked=missing=refchecks=skipped=0;unique=0
    with zipfile.ZipFile(GT) as z:
        keys=set(z.namelist())
        for c in range(1,6):
            t=pack_table()
            for b in range(123,243,12):
                f=STORE/'blocks'/f'{c}-{b:03d}.json';hs.update(hashlib.sha256(f.read_bytes()).digest());block=read(f);unique+=block['unique'];arms=block['arms']
                for i in range(12):
                    key=f'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame{b+i}_cam{c}.txt'
                    if key not in keys:missing+=1;continue
                    v=z.read(key).strip();bb=np.loadtxt(BytesIO(v),ndmin=2) if v else np.empty((0,4));truth=grid(bb,(288,360)).ravel()
                    ref=Counter()
                    for x,y,u,v in bb:ref[min(8,max(0,int(((y+v)*.5)/288*9)))*16+min(15,max(0,int(((x+u)*.5)/360*16)))]+=1
                    assert np.array_equal(truth,[ref[j] for j in range(144)]);refchecks+=1
                    for arm in 'LEJQ':
                        a=arms[arm][i];fresh=arms['Q' if arm in 'QJ' else 'L'][i];cur=np.array(a['grid']).ravel();fsh=np.array(fresh['grid']).ravel();err=cur!=truth;protect=err&(fsh==truth)
                        stage='normal' if arm in 'LQ' else 'interrupted' if 4<=i<=8 else 'recovery' if i>=9 else None
                        if stage is None:skipped+=1;continue
                        for m,ix in a['hold'].items():
                            hold=np.zeros(144,bool);hold[ix]=True;assert len(set(ix))==len(ix)==int(hold.sum())
                            expect=0 if not a['alert'] or m=='K' else 144 if m=='Z' else 36;assert len(ix)==expect
                            row=Counter(frames=1,alerts=int(a['alert']),cells=144,wrong=int(err.sum()),unknown=expect,wrong_hidden=int(np.sum(hold&err)),reported=144-expect,reported_wrong=int(np.sum(~hold&err)),preventable=int(protect.sum()),prevented=int(np.sum(hold&protect)),outside_alert=int(protect.sum()) if not a['alert'] else 0)
                            idx=set(ix);n=sum(j in idx and cur[j]!=truth[j] and fsh[j]==truth[j] for j in range(144));nr=sum(j not in idx and cur[j]!=truth[j] for j in range(144));assert row['prevented']==n and row['reported_wrong']==nr;checked+=144
                            t[stage][m].update(row)
            cc['cam'+str(c)]=t
    assert unique==seal['unique'] and hs.hexdigest()==seal['pred'];d=dict(cameras=cc,unique=unique,checked_policy_cells=checked,reference_frames=refchecks,missing_reference=missing,excluded_pre_fault_arm_frames=skipped)
    res=summarize(d);put(OUT/'counts.json',d);put(OUT/'summary.json',res);put(OUT/'seal.json',dict(**seal,ground_truth=GH))
    print('sources',unique,'scored',refchecks,'missing',missing,'scalar_cells',checked)
    print('rate',res['prevention'],'better_cams',res['better_cams'],'normal unknown',res['normal_unknown'],'criteria',res['criteria'])
    for st in res['sums']:
        print(st,{m:[v['cells'],v['wrong'],v['unknown'],v['preventable'],v['prevented'],v['outside_alert'],v['reported_wrong']] for m,v in res['sums'][st].items()})
    print('cameras',[(c,{m:v['interrupted'][m]['prevented'] for m in 'UDF'},v['interrupted']['F']['preventable']) for c,v in cc.items()])
if __name__=='__main__':main()
