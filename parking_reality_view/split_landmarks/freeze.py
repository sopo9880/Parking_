from pathlib import Path
import sys,os
P=Path(__file__).resolve().parent;root=P.parent;sys.path[:0]=[str(root/'stable_landmark'),str(root/'view_slot'),str(root/'view_change')]
from sl_io import cohorts,image,SRC,RAW,sha,put,canonical
from slot import describe,train,decide
from estimate import features,matches
from quorum import *
import cv2
from collections import defaultdict
S=Path(os.environ['LOCALAPPDATA'])/'ParkingSplitLandmarks20261218';BANKS=(('cam2','cam4','cam6'),('cam3','cam5','cam7'))
def splits(rows,co):
 d=defaultdict(lambda:defaultdict(list));uf=[];out={};excluded={rows[i]['pixel'] for tr,te,_ in co.values() for i in tr+te}
 for i,r in enumerate(rows):
    if r['source']=='pk_camera':uf.append((r['key'],i))
    elif r['source']=='cnr':cam,day,t=r['key'].split('/');d['cam'+cam][day].append((int(t),i))
 for g in co:
    if g=='ufpr05':ids=[i for _,i in sorted(uf)][96:128]
    else:
        ids=[]
        for day in sorted(d[g])[3:]:
            v=[i for _,i in sorted(d[g][day]) if rows[i]['pixel'] not in excluded];ids+=list(dict.fromkeys(v[:1]+v[-1:]))
    assert ids and not {rows[i]['pixel'] for i in ids}&excluded;out[g]=ids
 assert len({rows[i]['pixel'] for ids in out.values() for i in ids})==sum(map(len,out.values()));return out
def main():
 cv2.setNumThreads(1);rows,co=cohorts();src=SRC/'public-private.bin';assert sha(src)==RAW['public'][0];ev=splits(rows,co);banks=[];sizes=[];gamma=np.rint(255*(np.arange(256)/255)**1.6).astype(np.uint8)
 def pack(im):return describe(im),features(cv2.resize(im,(640,400),interpolation=cv2.INTER_AREA),'O')
 ids={i for g in ev for i in ev[g]}|{i for bank in BANKS for g in bank for i in co[g][0]};ims={}
 with src.open('rb') as fh:
    for i in sorted(ids):ims[i]=image(fh,rows[i])
 packets={i:pack(im) for i,im in ims.items()}
 for bank in BANKS:
    slots=[[packets[i] for i in co[g][0]] for g in bank];refs=[np.asarray([[v[0][k] for v in z] for z in slots]) for k in range(2)];mins=[train(z) for z in refs];land=[[z[j][1] for j in (1,5,9)] for z in slots];seen=[]
    def add(tag,truth,p):
        colour,desc=p;j=decide(refs,mins,colour)[-1];votes=[[evidence(*matches(ref,desc,True)) for ref in group] for group in land];seen.append([tag,truth,[j,*choice(votes)],votes]);
    for g,idx in ev.items():
        t=bank.index(g) if g in bank else -1;kind='known' if t>=0 else 'other_lot' if g=='ufpr05' else 'other_view'
        for n in idx:add(kind,t,packets[n]);
        if t<0:continue
        for n in idx:
            im=ims[n];h,w=im.shape;v=cv2.warpAffine(cv2.LUT(im,gamma),np.float32([[1,0,round(w*.01)],[0,1,round(h*.01)]]),(w,h),borderMode=cv2.BORDER_REFLECT101);add('shift',t,pack(v))
        for n in co[g][0][1::4]:add('replay',t,packets[n]);
        other=ev[bank[(t+1)%3]]
        for n,m in zip(idx,other):
            u=ims[n].copy();v=cv2.resize(ims[m],u.shape[::-1],interpolation=cv2.INTER_AREA);w=u.shape[1]//2;u[:,w:]=v[:,w:];add('mixture',-1,pack(u))
    print('sealed bank',len(seen),flush=True);banks.append(seen)
 raw=S/'frozen.json';put(raw,canonical(dict(banks=banks,counts={g:len(ix) for g,ix in ev.items()})));put(S/'seal.json',canonical(dict(raw=sha(raw),code={n:sha(P/n) for n in ('freeze.py','quorum.py','PROTOCOL_ko.md')})))
if __name__=='__main__':main()

